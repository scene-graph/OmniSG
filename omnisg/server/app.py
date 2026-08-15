"""FastAPI app: job API + static web frontend (OmniSG-Design.md §6.1).

M1 scope: text jobs, in-memory job store, results persisted under ./results/.
"""
from __future__ import annotations

import threading
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import omnisg
from ..core import planner
from ..llm import LLMClient, list_models, load_registry, model_status, resolve_model, save_override

app = FastAPI(title="OmniSG", version=omnisg.__version__)

_JOBS: dict[str, dict] = {}
_LOCK = threading.Lock()
_RESULTS_DIR = Path("results")


class CreateJob(BaseModel):
    text: str
    model: Optional[str] = None


def _serialize_steps(ctx) -> list[dict]:
    steps = []
    for s in ctx.steps:
        d = asdict(s)
        d.pop("output", None)  # fetched separately via /artifacts/{step}
        steps.append(d)
    return steps


def _run_job(job_id: str, source: str, modality: str, model: Optional[str],
             config: Optional[dict] = None) -> None:
    def on_step(ctx, record) -> None:
        with _LOCK:
            _JOBS[job_id]["steps"] = _serialize_steps(ctx)
            _JOBS[job_id]["artifacts"] = {
                s.id: s.output for s in ctx.steps if s.output is not None
            }

    try:
        graph = omnisg.parse(source, model=model, modality=modality,
                             config=config, on_step=on_step)
        out_dir = _RESULTS_DIR / job_id
        out_dir.mkdir(parents=True, exist_ok=True)
        graph.to_json(str(out_dir / "graph.json"))
        with _LOCK:
            _JOBS[job_id]["status"] = "done"
            _JOBS[job_id]["result"] = graph.model_dump(exclude_none=True)
    except Exception as exc:
        with _LOCK:
            _JOBS[job_id]["status"] = "error"
            _JOBS[job_id]["error"] = f"{type(exc).__name__}: {exc}"


def _new_job(modality: str, model: Optional[str], *, text: Optional[str] = None,
             source_file: Optional[str] = None, job_id: Optional[str] = None) -> str:
    job_id = job_id or uuid.uuid4().hex[:12]
    with _LOCK:
        _JOBS[job_id] = {
            "id": job_id,
            "status": "running",
            "modality": modality,
            "model": model,
            "text": text,
            "source_file": source_file,
            "steps": [],
            "artifacts": {},
            "result": None,
            "error": None,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
    return job_id


@app.get("/api/models")
def api_models() -> list[dict]:
    return list_models()


# ---- 评测（OmniSG-Design.md §8）：Web 与 CLI 共用 omnisg.eval 同一实现 ----

class EvalRequest(BaseModel):
    pred: object  # SceneGraph JSON 或数组
    gt: object
    protocols: Optional[list[str]] = None       # phrase/sgdet/sgcls/predcls
    triplet_metrics: Optional[list[str]] = None  # recall/ng_recall/mean_recall/topk_accuracy
    other_metrics: Optional[list[str]] = None    # predicate/nodes/grounding
    match: str = "synset"
    iou_threshold: float = 0.5
    ks: Optional[list[int]] = None  # Recall@K 的 K 值，默认 [20, 50, 100]
    vocab: Optional[dict] = None  # {"labels": [...], "predicates": [...]}


@app.post("/api/eval")
def api_eval(req: EvalRequest) -> dict:
    from omnisg.eval import evaluate

    try:
        return evaluate(req.pred, req.gt,
                        protocols=req.protocols or "all",
                        triplet_metrics=req.triplet_metrics or "all",
                        other_metrics=req.other_metrics or "all",
                        match=req.match, iou_threshold=req.iou_threshold,
                        ks=req.ks or [20, 50, 100], vocab=req.vocab)
    except Exception as exc:
        raise HTTPException(422, f"{type(exc).__name__}: {exc}")


@app.get("/api/eval/demo/{kind}")
def api_eval_demo(kind: str) -> FileResponse:
    if kind not in ("gold", "pred"):
        raise HTTPException(404, "unknown demo file")
    path = Path(f"examples/eval/{kind}.json")
    if not path.exists():
        raise HTTPException(404, "sample data missing (examples/eval/)")
    return FileResponse(path)


# ---- 示例图像（examples/images/，供前端 case example chips） ----

_EXAMPLE_DIRS = {"image": Path("examples/images"), "video": Path("examples/videos"),
                 "pointcloud": Path("examples/3D")}
_EXAMPLE_EXTS = {"image": {".jpg", ".jpeg", ".png", ".webp", ".bmp"},
                 "video": {".mp4", ".mov", ".avi", ".mkv"},
                 "pointcloud": {".ply", ".pcd"}}
# 3RScan 场景目录里作为示例入口的点云文件
_SCAN_PLY = "labels.instances.annotated.v2.ply"


@app.get("/api/examples")
def api_examples(kind: str = "image") -> list[dict]:
    directory = _EXAMPLE_DIRS.get(kind)
    if directory is None or not directory.is_dir():
        return []
    if kind == "pointcloud":
        # 3RScan 布局：每个场景一个目录，入口为标注点云；短名 = 目录前 8 位
        out = []
        for p in sorted(directory.iterdir()):
            if p.is_dir() and (p / _SCAN_PLY).exists():
                out.append({"name": f"{p.name[:8]}.ply",
                            "url": f"/api/examples/pointcloud/{p.name}.ply"})
        return out
    files = sorted(p for p in directory.iterdir()
                   if p.suffix.lower() in _EXAMPLE_EXTS[kind] and p.is_file())
    return [{"name": p.name, "url": f"/api/examples/{kind}/{p.name}"} for p in files]


@app.get("/api/examples/{kind}/{name}")
def api_example_file(kind: str, name: str) -> FileResponse:
    directory = _EXAMPLE_DIRS.get(kind)
    if directory is None:
        raise HTTPException(404, "unknown example kind")
    if kind == "pointcloud" and name.endswith(".ply"):
        # {scan_dir}.ply → 该场景目录下的标注点云（短名前缀匹配）
        stem = name[:-4]
        for p in sorted(directory.iterdir()):
            if p.is_dir() and p.name.startswith(stem) and (p / _SCAN_PLY).exists():
                return FileResponse(p / _SCAN_PLY, filename=name)
        raise HTTPException(404, "unknown example")
    path = (directory / name).resolve()
    # 路径安全：必须仍位于对应 examples 目录内且真实存在
    if (directory.resolve() not in path.parents or not path.is_file()
            or path.suffix.lower() not in _EXAMPLE_EXTS[kind]):
        raise HTTPException(404, "unknown example")
    return FileResponse(path)


# ---- API 配置（本地 demo 用；公网部署时应关闭此组端点） ----

class SaveModelConfig(BaseModel):
    name: str
    api_key: Optional[str] = None
    base_url: Optional[str] = None


@app.get("/api/settings/models")
def api_settings_models() -> list[dict]:
    registry = load_registry()
    return [model_status(m) for m in registry["models"]]


@app.post("/api/settings/save")
def api_settings_save(req: SaveModelConfig) -> dict:
    try:
        entry = resolve_model(req.name)
    except KeyError as exc:
        raise HTTPException(404, str(exc))
    if not (req.api_key or req.base_url):
        raise HTTPException(422, "nothing to save")
    save_override(entry["name"], api_key=req.api_key, base_url=req.base_url)
    return model_status(resolve_model(req.name))  # re-resolve with override applied


class AddModelConfig(BaseModel):
    name: str
    model_id: str
    base_url: str
    api_key: Optional[str] = None
    vision: bool = True


@app.post("/api/settings/add")
def api_settings_add(req: AddModelConfig) -> dict:
    """网页「Add model」：注册一个 OpenAI-compatible 自定义模型。"""
    from ..llm import save_custom_model

    builtin = {m["name"] for m in (load_registry() or {}).get("models", [])
               if not m.get("custom")}
    if req.name.strip() in builtin:
        raise HTTPException(422, f"{req.name!r} is a built-in model; "
                                 f"edit its key/base_url instead")
    try:
        save_custom_model(req.name, req.model_id, req.base_url,
                          api_key=req.api_key, vision=req.vision)
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    return model_status(resolve_model(req.name.strip()))


@app.delete("/api/settings/models/{name}")
def api_settings_delete(name: str) -> dict:
    from ..llm import remove_custom_model

    if not remove_custom_model(name):
        raise HTTPException(404, f"{name!r} is not a custom model")
    return {"removed": name}


@app.post("/api/settings/test")
def api_settings_test(req: SaveModelConfig) -> dict:
    try:
        entry = resolve_model(req.name)
    except KeyError as exc:
        raise HTTPException(404, str(exc))
    return LLMClient(entry).ping()


@app.post("/api/jobs", status_code=202)
def api_create_job(req: CreateJob) -> dict:
    if not req.text.strip():
        raise HTTPException(422, "text is empty")
    job_id = _new_job("text", req.model, text=req.text)
    threading.Thread(target=_run_job, args=(job_id, req.text, "text", req.model),
                     daemon=True).start()
    return {"job_id": job_id}


_GROUND_OPS = {
    "vlm_box_ground": {"label": "VLM bbox (no local model)", "requires": []},
    "sam2_box_ground": {"label": "SAM 2.1 fine mask", "requires": ["checkpoints/sam2"]},
    "sam3_cascade": {"label": "SAM 3 concept segmentation", "requires": ["checkpoints/sam3"]},
}
# 视频 grounding：sam2/sam3 都靠 SAM2 视频传播出稠密 track，区别在种子来源
_VIDEO_GROUND_OPS = {
    "vlm": {"label": "VLM boxes (sparse, no local model)", "requires": []},
    "sam2": {"label": "SAM 2 point+box seeds + dense tracking",
             "requires": ["checkpoints/sam2"]},
    "sam3": {"label": "SAM 3 mask seeds + dense tracking",
             "requires": ["checkpoints/sam2", "checkpoints/sam3"]},
}


def _ground_options(ops: dict, default: str) -> list[dict]:
    options = []
    for name, info in ops.items():
        missing = [r for r in info["requires"]
                   if not (Path(r) / "config.json").exists()]
        options.append({
            "name": name, "label": info["label"], "available": not missing,
            "hint": "" if not missing else "run: omnisg models download "
                    + " ".join(m.split("/")[-1] for m in missing),
            "default": name == default,
        })
    return options


@app.get("/api/operators")
def api_operators() -> dict:
    """各模态可选 grounding 算子及就绪状态（供前端选择器）。"""
    from omnisg import _resolve_config

    cfg = _resolve_config(None)
    image_default = ((cfg.get("operators") or {})
                     .get("image", {}).get("ground", "vlm_box_ground"))
    video_default = (cfg.get("video") or {}).get("ground", "sam2")
    return {"image": {"ground": _ground_options(_GROUND_OPS, image_default)},
            "video": {"ground": _ground_options(_VIDEO_GROUND_OPS, video_default)}}


@app.post("/api/jobs/upload", status_code=202)
def api_create_upload_job(file: Optional[UploadFile] = File(None),
                          model: Optional[str] = Form(None),
                          ground: Optional[str] = Form(None),
                          seg: Optional[str] = Form(None),
                          example: Optional[str] = Form(None)) -> dict:
    # 3D 示例走"原路径引用"而非拷贝：3RScan 场景的纹理 obj / semseg 等
    # 兄弟文件必须与 ply 同目录才能启用真色渲染与 GT 标签
    example_src: Optional[Path] = None
    if example:
        directory = _EXAMPLE_DIRS["pointcloud"]
        stem = example[:-4] if example.endswith(".ply") else example
        for p in sorted(directory.iterdir()) if directory.is_dir() else []:
            if p.is_dir() and p.name.startswith(stem) and (p / _SCAN_PLY).exists():
                example_src = p / _SCAN_PLY
                break
        if example_src is None:
            raise HTTPException(404, f"unknown 3D example {example!r}")
    elif file is None:
        raise HTTPException(422, "missing upload file")
    suffix = (".ply" if example_src
              else Path(file.filename or "upload").suffix.lower())
    try:
        modality = planner.detect_modality(f"x{suffix}", is_path=True)
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    if modality not in ("image", "video", "pointcloud"):
        raise HTTPException(422, f"{modality} upload not supported yet (RGB-D lands in M5-b)")
    config = None
    if ground:
        from omnisg import _resolve_config

        if modality == "video":
            if ground not in _VIDEO_GROUND_OPS:
                raise HTTPException(422, f"unknown video grounding backend {ground!r}")
            config = _resolve_config(None)
            config.setdefault("video", {})["ground"] = ground
        else:
            if ground not in _GROUND_OPS:
                raise HTTPException(422, f"unknown grounding operator {ground!r}")
            config = _resolve_config(None)  # 以全局配置为基底，仅覆盖本 job 的 ground 步骤
            config.setdefault("operators", {}).setdefault("image", {})["ground"] = ground
    if seg:
        if seg not in ("auto", "gt", "sam3", "geometric"):
            raise HTTPException(422, f"unknown 3D segmentation backend {seg!r}")
        from omnisg import _resolve_config

        config = config or _resolve_config(None)
        config.setdefault("pointcloud", {})["seg"] = seg
    job_id = uuid.uuid4().hex[:12]
    if example_src is not None:
        source = str(example_src)  # 引用原路径，不拷贝
    else:
        out_dir = _RESULTS_DIR / job_id
        out_dir.mkdir(parents=True, exist_ok=True)
        dest = out_dir / f"input{suffix}"
        dest.write_bytes(file.file.read())
        source = str(dest)
    _new_job(modality, model, source_file=source, job_id=job_id)
    threading.Thread(target=_run_job, args=(job_id, source, modality, model, config),
                     daemon=True).start()
    return {"job_id": job_id}


def _get_job(job_id: str) -> dict:
    with _LOCK:
        job = _JOBS.get(job_id)
        if job is None:
            raise HTTPException(404, f"unknown job {job_id}")
        return dict(job)


@app.get("/api/jobs/{job_id}")
def api_job_status(job_id: str) -> dict:
    job = _get_job(job_id)
    job.pop("result", None)  # status polling stays light
    return job


@app.get("/api/jobs/{job_id}/result")
def api_job_result(job_id: str) -> dict:
    job = _get_job(job_id)
    if job["status"] == "error":
        raise HTTPException(500, job["error"])
    if job["status"] != "done":
        raise HTTPException(409, "job not finished")
    return {
        "modality": job["modality"],
        "text": job.get("text"),
        "input_url": f"/api/jobs/{job_id}/input" if job.get("source_file") else None,
        "pc_url": (f"/api/jobs/{job_id}/pc"
                   if job["modality"] == "pointcloud" else None),
        "graph": job["result"],
    }


_PC_FILES = {"points.bin", "colors.bin", "instances.bin", "faces.bin"}


@app.get("/api/jobs/{job_id}/pc/{name}")
def api_job_pc_file(job_id: str, name: str) -> FileResponse:
    """3D viewer 的二进制 artifacts（pc_build_graph 落盘）。"""
    if name not in _PC_FILES:
        raise HTTPException(404, "unknown pc artifact")
    job = _get_job(job_id)
    src = job.get("source_file")
    if not src:
        raise HTTPException(404, "no source file")
    p = Path(src)
    path = p.parent / (p.stem + "_omnisg") / name
    if not path.is_file():
        raise HTTPException(404, "artifact not ready")
    return FileResponse(path)


@app.get("/api/jobs/{job_id}/input")
def api_job_input(job_id: str) -> FileResponse:
    job = _get_job(job_id)
    src = job.get("source_file")
    if not src or not Path(src).exists():
        raise HTTPException(404, "no input file for this job")
    return FileResponse(src)


@app.get("/api/jobs/{job_id}/artifacts/{step_id}")
def api_job_artifact(job_id: str, step_id: str) -> dict:
    job = _get_job(job_id)
    if step_id not in job["artifacts"]:
        raise HTTPException(404, f"no artifact for step {step_id}")
    return {"step": step_id, "output": job["artifacts"][step_id]}


_STATIC_DIR = Path(__file__).resolve().parent.parent / "web_static"
app.mount("/", StaticFiles(directory=str(_STATIC_DIR), html=True), name="static")
