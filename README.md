<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
    <img src="assets/logo.svg" alt="OmniSG" width="300">
  </picture>
</p>


<p align="center"><b>OmniSG — Omni-modal Scene Graph Platform</b></p>
<p align="center">
  <img alt="license" src="https://img.shields.io/badge/license-MIT-blue">
  <img alt="python" src="https://img.shields.io/badge/python-3.10%2B-blue">
  <img alt="platform" src="https://img.shields.io/badge/local-Mac%20MPS%20%7C%20CUDA%20%7C%20CPU-green">
</p>


Feed it <b>text, an image, a video, or a 3D point cloud</b> — OmniSG detects the modality,
orchestrates the right parsing pipeline, and returns a <b>unified scene graph JSON</b>
with modality-native grounding and an interactive web visualization.

![cover page](assets/images/parsing-image.png)

---

## What it does

| Modality | Pipeline | Grounding |
|---|---|---|
| **Text** | LLM parse → span alignment → verification | character spans (incl. coreference) |
| **Image** | VLM triplets → rule dedup → grounding → per-pair relation refinement | bbox + mask (VLM box / **SAM 2.1** / **SAM 3** concept segmentation) |
| **Video** | adaptive keyframes → per-frame SG → **SAM 2 dense track association** → temporal aggregation (gap bridging + change arbitration) → span recalibration | per-frame bbox/mask tracks + time ranges on nodes & edges |
| **3D point cloud** | multi-view mesh rendering → instance segmentation (GT / **SAM 3 multi-view** / geometric) → multi-view VLM labeling → **3DSSG-style geometric relations** | upright OBB + per-point instance indices |

Every modality outputs the same schema (`nodes / edges / groundings`), so visualization
and evaluation are shared. Nodes carry dual-granularity names (`label` = coarse class,
`raw_label` = free-form fine-grained); 3D edges likewise carry `predicate`
(3DSSG-standard, deterministically computed from geometry) plus `raw_predicate`
(natural language).

LLM/VLM calls go through an OpenAI-compatible model registry (GPT / Qwen-VL /
InternVL / vLLM / third-party proxies — one client covers them all). A built-in
**`mock` provider runs the entire stack offline** — every pipeline, test, and web
demo works without any API key.

## Quick start

```bash
conda create -n omnisg python=3.10 && conda activate omnisg
pip install -e ".[image,video,pointcloud]"   # torch/transformers/opencv/plyfile/scipy

# local segmentation weights (optional but recommended)
omnisg models download sam2     # SAM 2.1 hiera-large → checkpoints/sam2  (~1.7 GB)
omnisg models download sam3     # SAM 3 (gated HF repo, accept license first) → checkpoints/sam3 (~6.4 GB)

cp .env.example .env            # fill in OPENAI_API_KEY etc. (or skip and use the mock model)
omnisg serve                    # → http://127.0.0.1:8230
```

The web UI has four input tabs (text / image / video / 3D), a live pipeline progress
view, and modality-native result views, all linked to the interactive graph — a
step-by-step walkthrough (every modality, model setup, evaluation, with screenshots)
is in **[WebUI_README.md](WebUI_README.md)**.


### CLI

```bash
omnisg parse "A young girl feeds pigeons near the fountain."   # text
omnisg parse photo.jpg --model gpt-4o                          # image
omnisg parse clip.mp4                                          # video (SAM2 dense tracking)
omnisg parse scan.ply                                          # 3D point cloud
omnisg eval pred.json gold.json --protocols sgdet,predcls --report report.md
omnisg config gpt-4o --key sk-... --base-url https://proxy/v1 --test
```

### Python SDK

```python
from omnisg import parse

graph = parse("photo.jpg", model="gpt-4o")        # modality auto-detected
graph = parse("scan.ply",  config={"pointcloud": {"seg": "sam3"}})
print(graph.to_json())                            # unified SceneGraph JSON

from omnisg.eval import evaluate
report = evaluate(pred_graph, gold_graph, protocols="all", match="synset")
```

The complete reference — every CLI flag, SDK parameter, model-selection recipe, and
configuration key — is in **[api_README.md](api_README.md)** (also served in-app at `/api.html`).

## Evaluation

Four standard protocols — **PredCls / SGCls / SGDet** (localization-aware, Hungarian
node correspondence at IoU ≥ 0.5) and **phrase** (triplet-only) — each reporting
Recall@K, No-Graph-Constraint Recall@K, Mean Recall@K and Top-K accuracy, plus
predicate accuracy, node P/R/F1, grounding IoU. Open-vocabulary matching comes in
four modes: `closed` (exact), `exact` (+singularization), `synset` (WordNet, 2-hop
hypernyms), `soft` (embedding similarity). A GQA converter is included
(`omnisg.eval.converters.gqa`); the web eval page and CLI share one implementation.

## Configuration

- `configs/config.yaml` — pipeline behavior: image `grounding_batch` / `refine_batch`
  (precision vs. cost), per-modality operator overrides (`operators.image.ground:
  sam3_cascade`), `video.*` (keyframe sampling, gap tolerance, `propagate_stride`
  to trade tracking density for speed), `pointcloud.*` (segmentation backend,
  render views, label votes, relation gating).
- `configs/models.yaml` — model registry; add a model = add one entry
  (name / provider / base_url / model_id / api_key / capabilities).
  Keys resolve from `.env`; per-model overrides written by the web ⚙ API settings
  panel live in `configs/models.local.yaml` (git-ignored).

## Local models (vLLM / LMDeploy / SGLang / Ollama)

OmniSG talks to every LLM/VLM through one OpenAI-compatible client, so **any local
inference server that speaks the OpenAI protocol plugs in without code changes** —
this is the designated extension point for self-hosted models.

```bash
# 1. serve a vision model locally, e.g.
vllm serve Qwen/Qwen2.5-VL-7B-Instruct --port 8000
# or: lmdeploy serve api_server OpenGVLab/InternVL3-8B --server-port 23333
# or: ollama serve   (endpoint: http://localhost:11434/v1)

# 2. register it — either in the web UI (⚙ API → “+ Add model”:
#    name / model_id / base_url=http://localhost:8000/v1 / key blank / vision ✓),
#    or as one entry in configs/models.yaml (commented templates included):
omnisg config            # verify it resolves, then test connectivity
omnisg parse photo.jpg --model qwen-vl-local
```

Notes:

- local endpoints usually need **no API key** — leave the field blank / omit it;
- image / video / 3D pipelines require `capabilities: [text, vision]`;
- models added via the web panel persist in `configs/models.local.yaml`
  (git-ignored) and are available to the CLI/SDK too;
- for a future non-HTTP backend (e.g. in-process transformers), implement a new
  `provider` in `omnisg/llm/client.py` — `LLMClient.chat_json` dispatches on the
  provider field, and the offline `mock` provider shows the pattern.

## Example data

Only license-clean samples ship with the repo (`examples/text_demo.txt`,
`examples/eval/{gold,pred}.json`). The datasets used during development are **not
redistributable** and are git-ignored — fetch them yourself and drop them in place:

- **3D**: [3RScan](https://github.com/WaldJohannaU/3RScan) scans +
  [3DSSG](https://3dssg.github.io/) annotations → `examples/3D/<scan_id>/`
  (the annotated PLY is auto-detected; textured mesh in the same folder enables
  true-color rendering, `semseg.v2.json` enables GT upper-bound segmentation)
- **Images**: any photos → `examples/images/`
- **Videos**: any short clips → `examples/videos/`
- **Eval**: [GQA](https://cs.stanford.edu/people/dorarad/gqa/) scene graphs →
  `datasets/GQA/`, then `python scripts/prepare_gqa_sample.py`

## Project layout

```
omnisg/
  core/         schema (unified SceneGraph), modality detection, pipeline runner
  pipelines/    per-modality step DAGs (YAML, operators swappable per step)
  operators/    text_* / image_* / video_* / pc_*  pipeline operators
  vision/       SAM2 / SAM2-video / SAM3 backends, point-cloud rendering, RLE
  llm/          model registry + OpenAI-compatible client (+ offline mock)
  eval/         protocols, matchers, metrics, dataset converters
  server/       FastAPI job API
  web_static/   no-build frontend (cytoscape + three.js, vendored)
```

## Updates

- [x] text · image (SAM2/SAM3) · evaluation · M4 video (dense tracking) · 3D point cloud · 3DSSG evaluation (converter + upper-bound study)
- [ ] PyPI release, Dockerfile
- [ ] Support representative SG dataset evaluation, such as VG-150, PSG, GQA, etc.
- [ ] RGB-D sequences (ConceptGraphs-style back-projection, shares the 3D tail)



## License

MIT (see `LICENSE`). SAM 2 / SAM 3 weights are downloaded separately under Meta's licenses; 3DSSG class/predicate vocabularies in `omnisg/resources/` follow the 3DSSG release; vendored cytoscape.js & three.js keep their MIT licenses.
