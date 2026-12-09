"""Model registry + unified chat client (OmniSG-Design.md §3.4).

Nearly every target service (OpenAI, DashScope, vLLM/LMDeploy/SGLang local
deployments, third-party proxies) speaks the OpenAI chat-completions protocol,
so one HTTP client covers them all. `mock` is an offline provider for
development and tests.

Config sources, later wins:
  configs/models.yaml (registry) → env vars via ${VAR} (.env auto-loaded)
  → configs/models.local.yaml (per-model overrides written by the web
    settings UI / `omnisg config`; holds literal keys, keep it out of git)
"""
from __future__ import annotations

import copy
import json
import os
import re
import threading
from pathlib import Path
from typing import Optional

import httpx
import yaml

_ENV_VAR = re.compile(r"\$\{([A-Z0-9_]+)\}")

LOCAL_OVERRIDES_PATH = "configs/models.local.yaml"

DEFAULT_REGISTRY = {
    "models": [
        {"name": "gpt-4o", "provider": "openai", "model_id": "gpt-4o",
         "api_key": "${OPENAI_API_KEY}", "capabilities": ["text", "vision"]},
        {"name": "mock", "provider": "mock", "model_id": "mock",
         "capabilities": ["text", "vision"]},
    ],
    "default": "mock",
}

_PROVIDER_BASE_URLS = {"openai": "https://api.openai.com/v1"}


def _expand_env(value: Optional[str]) -> Optional[str]:
    if not isinstance(value, str):
        return value
    return _ENV_VAR.sub(lambda m: os.environ.get(m.group(1), ""), value)


def _load_dotenv(path: str = ".env") -> None:
    """Minimal .env loader (no dependency): KEY=VALUE lines, env vars win."""
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def _load_overrides() -> dict:
    p = Path(LOCAL_OVERRIDES_PATH)
    if not p.exists():
        return {}
    return (yaml.safe_load(p.read_text(encoding="utf-8")) or {}).get("overrides", {})


def save_override(name: str, api_key: Optional[str] = None,
                  base_url: Optional[str] = None) -> None:
    """Persist a per-model override (web settings UI / CLI). Empty values ignored.

    Custom models get their entry rewritten in place; built-in models go into the overrides section."""
    data = _load_local()
    custom = next((m for m in data.get("custom_models") or []
                   if m.get("name") == name), None)
    if custom is not None:
        if api_key:
            custom["api_key"] = api_key.strip()
        if base_url:
            custom["base_url"] = base_url.strip().rstrip("/")
    else:
        entry = data.setdefault("overrides", {}).setdefault(name, {})
        if api_key:
            entry["api_key"] = api_key.strip()
        if base_url:
            entry["base_url"] = base_url.strip().rstrip("/")
    _save_local(data)


def _load_local() -> dict:
    p = Path(LOCAL_OVERRIDES_PATH)
    if not p.exists():
        return {}
    return yaml.safe_load(p.read_text(encoding="utf-8")) or {}


def _save_local(data: dict) -> None:
    p = Path(LOCAL_OVERRIDES_PATH)
    p.parent.mkdir(parents=True, exist_ok=True)
    header = ("# Local model overrides & custom models (written by the web "
              "settings UI / omnisg config).\n# Contains plaintext keys — do "
              "not commit.\n")
    p.write_text(header + yaml.safe_dump(data, allow_unicode=True),
                 encoding="utf-8")


def save_custom_model(name: str, model_id: str, base_url: str,
                      api_key: Optional[str] = None,
                      vision: bool = True) -> None:
    """Web "Add model": create/update a user-defined custom model (OpenAI-compatible)."""
    name = name.strip()
    if not name or not model_id.strip() or not base_url.strip():
        raise ValueError("name, model_id and base_url are all required")
    data = _load_local()
    customs = data.setdefault("custom_models", [])
    entry = {
        "name": name, "provider": "openai",
        "model_id": model_id.strip(),
        "base_url": base_url.strip().rstrip("/"),
        "capabilities": ["text", "vision"] if vision else ["text"],
        "custom": True,
    }
    if api_key and api_key.strip():
        entry["api_key"] = api_key.strip()
    else:  # keep the stored key (editing a same-named model with an empty key = leave it unchanged)
        prev = next((m for m in customs if m.get("name") == name), None)
        if prev and prev.get("api_key"):
            entry["api_key"] = prev["api_key"]
    data["custom_models"] = [m for m in customs if m.get("name") != name] + [entry]
    _save_local(data)


def remove_custom_model(name: str) -> bool:
    """Delete a custom model (built-in models cannot be deleted). Returns whether an entry was removed."""
    data = _load_local()
    customs = data.get("custom_models") or []
    kept = [m for m in customs if m.get("name") != name]
    if len(kept) == len(customs):
        return False
    data["custom_models"] = kept
    _save_local(data)
    return True


def load_registry(path: Optional[str] = None) -> dict:
    """Search order: explicit path > $OMNISG_MODELS > ./configs/models.yaml > built-in.
    Local overrides (models.local.yaml) are merged on top, per model name;
    user-added custom models are appended after the built-ins."""
    _load_dotenv()  # pick up API keys from ./.env before expanding ${...}
    registry = None
    for cand in [path, os.environ.get("OMNISG_MODELS"), "configs/models.yaml"]:
        if cand and Path(cand).exists():
            registry = yaml.safe_load(Path(cand).read_text(encoding="utf-8"))
            break
    registry = copy.deepcopy(registry or DEFAULT_REGISTRY)
    overrides = _load_overrides()
    for m in registry["models"]:
        for k, v in (overrides.get(m["name"]) or {}).items():
            if v:
                m[k] = v
    builtin = {m["name"] for m in registry["models"]}
    for m in _load_local().get("custom_models") or []:
        if m.get("name") and m["name"] not in builtin:
            registry["models"].append(copy.deepcopy(m))
    return registry


def list_models(registry: Optional[dict] = None) -> list[dict]:
    registry = registry or load_registry()
    return [
        {"name": m["name"], "capabilities": m.get("capabilities", ["text"]),
         "default": m["name"] == registry.get("default")}
        for m in registry["models"]
    ]


def resolve_model(name: Optional[str] = None, registry: Optional[dict] = None) -> dict:
    registry = registry or load_registry()
    name = name or registry.get("default") or registry["models"][0]["name"]
    for m in registry["models"]:
        if m["name"] == name:
            return m
    raise KeyError(f"model {name!r} not in registry (available: "
                   f"{[m['name'] for m in registry['models']]})")


def mask_key(key: str) -> str:
    if not key:
        return ""
    if len(key) <= 10:
        return key[:2] + "…"
    return f"{key[:6]}…{key[-4:]}"


def model_status(entry: dict) -> dict:
    """Effective config for the settings UI — never returns the full key."""
    template = entry.get("api_key")
    key = _expand_env(template) or ""
    env_vars = _ENV_VAR.findall(template) if template else []
    return {
        "name": entry["name"],
        "provider": entry["provider"],
        "model_id": entry.get("model_id"),
        "base_url": _expand_env(entry.get("base_url"))
                    or _PROVIDER_BASE_URLS.get(entry["provider"], ""),
        "capabilities": entry.get("capabilities", ["text"]),
        "key_required": entry["provider"] != "mock",
        "key_set": bool(key) or entry["provider"] == "mock",
        "key_preview": mask_key(key),
        "key_env": env_vars[0] if env_vars else None,
        "custom": bool(entry.get("custom")),  # user-defined custom model (deletable)
    }


class LLMClient:
    def __init__(self, model_entry: dict, timeout: float = 120.0):
        self.entry = model_entry
        self.timeout = timeout

    # -- shared endpoint resolution -------------------------------------
    def _endpoint(self) -> tuple[str, dict]:
        base_url = _expand_env(self.entry.get("base_url")) or _PROVIDER_BASE_URLS.get(
            self.entry["provider"]
        )
        if not base_url:
            raise ValueError(f"model {self.entry['name']!r}: no base_url and unknown "
                             f"provider {self.entry['provider']!r}")
        key_template = self.entry.get("api_key")
        api_key = _expand_env(key_template) or ""
        if key_template and not api_key:
            env_vars = _ENV_VAR.findall(key_template)
            var = env_vars[0] if env_vars else "API key"
            raise RuntimeError(
                f"Model {self.entry['name']!r} is missing an API key: env var {var} "
                f"is not set. Configure it via the \"⚙ API\" panel (top right), or put "
                f"{var}=... in .env at the project root and restart omnisg serve. "
                f"For an offline demo, pick the mock model."
            )
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        return base_url.rstrip("/"), headers

    def _post_chat(self, payload: dict, timeout: Optional[float] = None) -> httpx.Response:
        base_url, headers = self._endpoint()
        deadline = timeout or self.timeout
        payload = dict(payload)
        if self.entry.get("model_id") == "gpt-5.6-luna":
            # Luna uses the reasoning-model Chat Completions parameters.
            # A fixed temperature is rejected when reasoning is enabled.
            legacy_max_tokens = payload.pop("max_tokens", None)
            payload.pop("temperature", None)
            payload.setdefault("reasoning_effort", "low")
            payload.setdefault(
                "max_completion_tokens",
                legacy_max_tokens or self.entry.get("max_completion_tokens", 4096),
            )
        # Hard total-duration deadline: httpx's read timeout measures the gap
        # between bytes, so proxy services that drip-feed the response can hang
        # a request forever (especially common for large vision requests). Run
        # the request in a daemon thread and abandon it with a clear error once
        # the total deadline is exceeded.
        box: dict = {}

        def _do():
            try:
                box["resp"] = httpx.post(f"{base_url}/chat/completions", json=payload,
                                         headers=headers, timeout=deadline)
            except Exception as exc:
                box["exc"] = exc

        worker = threading.Thread(target=_do, daemon=True)
        worker.start()
        worker.join(deadline + 15)
        if worker.is_alive():
            raise RuntimeError(
                f"Model {self.entry['name']!r}: request to {base_url} exceeded the "
                f"{deadline:.0f}s total deadline and was abandoned (the endpoint is "
                f"likely queuing or drip-feeding vision requests). Try a faster "
                f"endpoint, or the mock model for offline runs."
            )
        if "exc" in box:
            raise box["exc"]
        resp = box["resp"]
        if resp.status_code in (401, 403):
            hint = ""
            try:
                hint = resp.json().get("error", {}).get("message", "")[:200]
            except Exception:
                pass
            raise RuntimeError(
                f"Model {self.entry['name']!r}: API key rejected by {base_url} "
                f"(HTTP {resp.status_code}). {hint} — if your key is from a "
                f"third-party proxy, set this model's base_url to the proxy address "
                f"in the \"⚙ API\" settings."
            )
        if resp.is_error:
            hint = ""
            try:
                hint = resp.json().get("error", {}).get("message", "")[:500]
            except Exception:
                hint = resp.text[:500]
            raise RuntimeError(
                f"Model {self.entry['name']!r}: request failed with HTTP "
                f"{resp.status_code}. {hint}"
            )
        return resp

    # -- public API ------------------------------------------------------
    def chat_json(self, system: str, user: str,
                  images: Optional[list[str]] = None,
                  history: Optional[list[dict]] = None) -> dict:
        """One chat turn that must return a JSON object.

        `images`: local file paths, sent as base64 data URLs (OpenAI vision
        format, also spoken by qwen-vl / internvl / minicpm-v endpoints).
        `history`: previous messages; optional images contain local file paths.
        History is copied and encoded separately for each parallel request.
        """
        if self.entry["provider"] == "mock":
            return _mock_dispatch(user, images)
        if (images or any(turn.get("images") for turn in (history or []))) and "vision" not in self.entry.get("capabilities", []):
            raise RuntimeError(f"Model {self.entry['name']!r} has no vision capability; "
                               f"switch to a vision-capable model (top right)")
        if images:
            content: list = [{"type": "text", "text": user}]
            for path in images:
                content.append({"type": "image_url",
                                "image_url": {"url": _image_data_url(path)}})
        else:
            content = user
        # Copy history per request: parallel continuations never mutate shared turns.
        messages = [{"role": "system", "content": system}]
        for turn in history or []:
            encoded = copy.deepcopy(turn)
            paths = encoded.pop("images", [])
            if paths:
                text_content = encoded["content"]
                encoded["content"] = ([{"type": "text", "text": text_content}]
                                      if isinstance(text_content, str) else text_content)
                encoded["content"].extend(
                    {"type": "image_url", "image_url": {"url": _image_data_url(path)}}
                    for path in paths
                )
            messages.append(encoded)
        messages.append({"role": "user", "content": content})
        payload = {
            "model": self.entry["model_id"],
            "messages": messages,
            "temperature": 0,
            "response_format": {"type": "json_object"},
        }
        resp = self._post_chat(payload)
        text = resp.json()["choices"][0]["message"]["content"]
        return _parse_json_content(text)

    def ping(self) -> dict:
        """Cheap connectivity check for the settings UI. Returns {ok, message}."""
        if self.entry["provider"] == "mock":
            return {"ok": True, "message": "mock model needs no configuration"}
        try:
            self._post_chat({
                "model": self.entry["model_id"],
                "messages": [{"role": "user", "content": "ping"}],
                "max_tokens": 1,
            }, timeout=20.0)
            return {"ok": True, "message": "connection OK"}
        except Exception as exc:
            return {"ok": False, "message": str(exc)[:400]}


_IMAGE_MIME = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png",
               ".webp": "image/webp", ".bmp": "image/bmp"}


def _image_data_url(path: str) -> str:
    import base64

    ext = Path(path).suffix.lower()
    mime = _IMAGE_MIME.get(ext, "image/png")
    data = base64.b64encode(Path(path).read_bytes()).decode()
    return f"data:{mime};base64,{data}"


def _parse_json_content(content: str) -> dict:
    """Tolerate models that wrap JSON in markdown fences despite json mode."""
    content = content.strip()
    if content.startswith("```"):
        content = re.sub(r"^```[a-zA-Z]*\n?|```$", "", content).strip()
    return json.loads(content)


# ---------------------------------------------------------------- mock provider


def _mock_dispatch(user_prompt: str, images: Optional[list[str]]) -> dict:
    if images:
        if "discover nodes only" in user_prompt.lower():
            return _mock_node_discovery()
        if '"task": "discover_missing_nodes"' in user_prompt.lower():
            return {"new_nodes": [], "retry_existing": []}
        if '"task": "verify_duplicate_objects"' in user_prompt.lower():
            return _mock_duplicate_verification(user_prompt)
        if '"task": "name_instances"' in user_prompt.lower():
            task = json.loads(user_prompt)
            return {"results": [{"node_id": n["node_id"],
                                 "fine_label": _MOCK_FINE_LABELS.get(n["label"], n["label"])}
                                for n in task["nodes"]]}
        if '"task": "refine_grounding"' in user_prompt.lower():
            return _mock_ground_refinement(user_prompt)
        if '\"task\": \"predict_relation_batch\"' in user_prompt.lower():
            task = json.loads(user_prompt)
            rows = []
            for pair in task["pairs"]:
                single = _mock_pair_relations("Pair: " + json.dumps(pair))
                rows.append({"pair_id": pair["pair_id"], "relations": single["relations"]})
            return {"results": rows}
        if "predict visible relation(s) for this pair" in user_prompt.lower():
            return _mock_pair_relations(user_prompt)
        if "refine this relation" in user_prompt.lower():
            return _mock_refine_pair(user_prompt)
        if "draft scene graph" in user_prompt.lower():
            return _mock_refine(user_prompt)
        if "single video frame" in user_prompt.lower():
            return _mock_frame_sg(user_prompt)
        if "relation actually change" in user_prompt.lower():
            return _mock_arbitrate(user_prompt)
        if "scene inventory" in user_prompt.lower():
            return {"concepts": ["floor", "wall", "table", "box"]}
        if "3d object instance" in user_prompt.lower():
            return _mock_pc_label(user_prompt)
        if "refine this 3d relation" in user_prompt.lower():
            return {"predicate": "none"}
        if "locate this entity" in user_prompt.lower():
            return _mock_locate_one(user_prompt)
        if "locate these entities" in user_prompt.lower():
            return _mock_locate_batch()
        return _mock_image_triplets()
    return _mock_parse(user_prompt)


# Fixed offline demo scene: girl / dog / ball / tree (bbox in 0-1000 normalized coordinates)
_MOCK_SCENE = {
    "girl": {"label": "girl", "attributes": ["young"], "bbox_1000": [340, 240, 560, 860]},
    "dog": {"label": "dog", "attributes": ["brown"], "bbox_1000": [590, 560, 800, 880]},
    "ball": {"label": "ball", "attributes": ["red"], "bbox_1000": [455, 465, 545, 560]},
    "tree": {"label": "tree", "attributes": [], "bbox_1000": [40, 40, 330, 780]},
}


def _mock_image_triplets() -> dict:
    return {
        "entities": [
            {"name": name, "label": v["label"], "attributes": v["attributes"]}
            for name, v in _MOCK_SCENE.items()
        ],
        "relations": [
            {"subject": "girl", "predicate": "holding", "object": "ball"},
            {"subject": "girl", "predicate": "is holding", "object": "ball"},  # redundant, for the dedup demo
            {"subject": "dog", "predicate": "next to", "object": "girl"},
            {"subject": "girl", "predicate": "beside", "object": "dog"},       # reversed redundancy
            {"subject": "tree", "predicate": "behind", "object": "girl"},
        ],
    }


def _mock_node_discovery() -> dict:
    """Node-only version of the fixed image scene used by the offline demo."""
    return {"nodes": [
        {"name": name, "label": item["label"],
         "referring_expression": f"the {item['label']} instance in the image",
         "attributes": item["attributes"], "confidence": 0.95}
        for name, item in _MOCK_SCENE.items()
    ]}


def _mock_ground_refinement(user_prompt: str) -> dict:
    """Keep deterministic mock boxes unchanged during the visual refinement pass."""
    try:
        task = json.loads(user_prompt)
    except json.JSONDecodeError:
        return {"group_id": "", "results": []}
    return {
        "group_id": task.get("group_id", ""),
        "results": [{
            "temp_id": target.get("temp_id"),
            "action": "keep",
            "refined_bbox_1000": target.get("initial_bbox_1000"),
            "issues": [],
            "confidence": 0.95,
            "reason": "The deterministic mock keeps the valid initial box.",
        } for target in task.get("targets", [])],
    }


def _mock_duplicate_verification(user_prompt: str) -> dict:
    """Keep every pair; targeted tests can override this deterministic response."""
    try:
        task = json.loads(user_prompt)
    except json.JSONDecodeError:
        return {"results": []}
    return {"results": [{
        "pair_id": panel.get("pair_id"),
        "target_temp_id": (panel.get("target") or {}).get("temp_id"),
        "action": "keep", "duplicate_of": None, "confidence": 0.95,
        "reason": "The deterministic mock keeps the supplemental target.",
    } for panel in task.get("panels", [])]}


def _mock_pair_relations(user_prompt: str) -> dict:
    match = re.search(r"^Pair:\s*(\{.*\})$", user_prompt, re.MULTILINE)
    if not match:
        return {"task_id": "", "relations": []}
    try:
        pair = json.loads(match.group(1))
    except json.JSONDecodeError:
        return {"task_id": "", "relations": []}
    a, b = pair.get("A_label", ""), pair.get("B_label", "")
    task_match = re.search(r"^task_id:\s*(.+)$", user_prompt, re.MULTILINE)
    task_id = task_match.group(1).strip() if task_match else pair.get("task_id", "")
    relation = None
    if {a, b} == {"girl", "dog"}:
        relation = ("next to", "A", "B")
    elif {a, b} == {"girl", "ball"}:
        relation = ("holding", "A", "B") if a == "girl" else ("holding", "B", "A")
    elif {a, b} == {"tree", "girl"}:
        relation = ("behind", "A", "B") if a == "tree" else ("behind", "B", "A")
    relations = ([{"subject": relation[1], "predicate": relation[0],
                   "object": relation[2], "confidence": 0.9}]
                 if relation else [])
    return {"task_id": task_id, "relations": relations}


# Per-frame demo script (frame indices assume 8-frame sampling; out-of-range clamps to 7): girl/dog/ball/tree,
# relations change over time: holding(f2,f4) vs carrying(f3) demo arbitration unification,
# beside(f2) demos within-frame synonym normalization, throwing→chasing is a real relation change.
_MOCK_FRAME_SCRIPT = {
    0: (["girl", "tree"], [("tree", "behind", "girl")]),
    1: (["girl", "tree", "dog"],
        [("tree", "behind", "girl"), ("dog", "next to", "girl")]),
    2: (["girl", "tree", "dog", "ball"],
        [("girl", "holding", "ball"), ("dog", "beside", "girl"),
         ("tree", "behind", "girl")]),
    3: (["girl", "tree", "dog", "ball"],
        [("girl", "carrying", "ball"), ("dog", "next to", "girl")]),
    4: (["girl", "tree", "dog", "ball"],
        [("girl", "holding", "ball"), ("dog", "next to", "girl")]),
    5: (["girl", "tree", "dog", "ball"],
        [("girl", "throwing", "ball"), ("dog", "next to", "girl")]),
    6: (["girl", "tree", "dog", "ball"], [("dog", "chasing", "ball")]),
    7: (["girl", "tree", "dog", "ball"], [("dog", "chasing", "ball")]),
}


def _mock_frame_sg(user_prompt: str) -> dict:
    """Per-frame parsing protocol: read the frame number from 'Frame index: N' and return that frame's entities+relations per the script."""
    match = re.search(r"^Frame index:\s*(\d+)$", user_prompt, re.MULTILINE)
    idx = min(int(match.group(1)), max(_MOCK_FRAME_SCRIPT)) if match else 0
    names, rels = _MOCK_FRAME_SCRIPT[idx]
    return {
        "entities": [
            {"name": n, "label": _MOCK_SCENE[n]["label"],
             "attributes": _MOCK_SCENE[n]["attributes"],
             "bbox_1000": _MOCK_SCENE[n]["bbox_1000"]}
            for n in names
        ],
        "relations": [{"subject": s, "predicate": p, "object": o}
                      for s, p, o in rels],
    }


# 3D instance naming mock: deterministic answers keyed by the Dominant color hint in the prompt
# (matches the synthetic test scene: gray=floor, white=wall, brown=table, red=box)
_MOCK_PC_LABELS = {
    "gray": ("floor", "gray concrete floor"),
    "white": ("wall", "white plaster wall"),
    "brown": ("table", "wooden table"),
    "red": ("box", "red cardboard box"),
}


def _mock_pc_label(user_prompt: str) -> dict:
    match = re.search(r"^Dominant color:\s*(\w+)$", user_prompt, re.MULTILINE)
    color = match.group(1).lower() if match else ""
    label, raw = _MOCK_PC_LABELS.get(color, ("object", f"{color} object"))
    return {"label": label, "raw_label": raw, "attributes": [color] if color else []}


# Arbitration ruling table: these two predicates describe the same continuous relation → unify to the value
_MOCK_SAME_RELATION = {frozenset({"holding", "carrying"}): "holding"}


def _mock_arbitrate(user_prompt: str) -> dict:
    """Temporal arbitration protocol: parse the Earlier/Later predicates and answer per the ruling table whether the relation actually changed."""
    earlier = re.search(r'Earlier predicate:\s*"([^"]+)"', user_prompt)
    later = re.search(r'Later predicate:\s*"([^"]+)"', user_prompt)
    if earlier and later:
        pair = frozenset({earlier.group(1), later.group(1)})
        if pair in _MOCK_SAME_RELATION:
            return {"same": True, "predicate": _MOCK_SAME_RELATION[pair]}
    return {"same": False}


def _mock_locate_batch() -> dict:
    return {"boxes": [{"name": name, "bbox_1000": v["bbox_1000"]}
                      for name, v in _MOCK_SCENE.items()]}


def _mock_locate_one(user_prompt: str) -> dict:
    """Per-entity localization protocol: take the name from the prompt's 'Entity: xxx' line and return that entity's box and representative point."""
    match = re.search(r"^Entity:\s*(.+)$", user_prompt, re.MULTILINE)
    name = match.group(1).strip().lower() if match else ""
    scene = _MOCK_SCENE.get(name)
    if not scene:
        return {"found": False}
    box = scene["bbox_1000"]
    center = [(box[0] + box[2]) // 2, (box[1] + box[3]) // 2]
    return {"found": True, "bbox_1000": box, "point_1000": center}


_MOCK_FINE_LABELS = {
    "girl": "little girl in red coat",
    "dog": "brown puppy",
    "ball": "red rubber ball",
    "tree": "tall oak tree",
}
_MOCK_FINE_PREDICATES = {
    "holding": "holding up",
    "next to": "sitting beside",
    "behind": "towering behind",
}


def _mock_refine_pair(user_prompt: str) -> dict:
    """Per-pair refinement protocol: parse the JSON after 'Pair:' and return deterministic refinements."""
    try:
        pair = json.loads(user_prompt.rsplit("Pair:", 1)[-1].strip())
    except Exception:
        return {}
    subj = (pair.get("subject") or {}).get("label", "")
    obj = (pair.get("object") or {}).get("label", "")
    draft = pair.get("draft_predicate", "")
    return {
        "predicate": _MOCK_FINE_PREDICATES.get(draft, draft),
        "subject_fine_label": _MOCK_FINE_LABELS.get(subj, f"detailed {subj}"),
        "object_fine_label": _MOCK_FINE_LABELS.get(obj, f"detailed {obj}"),
    }


def _mock_refine(user_prompt: str) -> dict:
    """Parse the draft graph embedded in the prompt, return deterministic refinements."""
    try:
        draft = json.loads(user_prompt.rsplit("Draft graph:", 1)[-1].strip())
    except Exception:
        return {"nodes": [], "edges": []}
    return {
        "nodes": [
            {"id": n["id"],
             "fine_label": _MOCK_FINE_LABELS.get(n.get("label"), f"detailed {n.get('label')}")}
            for n in draft.get("nodes", [])
        ],
        "edges": [
            {"id": e["id"],
             "predicate": _MOCK_FINE_PREDICATES.get(e.get("predicate"), e.get("predicate"))}
            for e in draft.get("edges", [])
        ],
    }

_MOCK_STOPWORDS = set(
    "the a an is are was were be been being and or of in on at to for with by from "
    "as it its this that these those he she they we you i his her their our your my "
    "there here not no yes but if then than so very just about into over under".split()
)


def _mock_parse(user_prompt: str) -> dict:
    """Deterministic offline parse so the whole stack runs without an API key.

    Heuristic, not clever: nouns ≈ repeated/capitalized tokens; relations chain
    entities that co-occur in a sentence via the verb-ish token between them.
    The prompt passed here contains the source text after the last '---' marker
    (see operators/text_llm.py).
    """
    text = user_prompt.rsplit("---", 1)[-1].strip()
    token_re = re.compile(r"[A-Za-z][A-Za-z-]+")
    seen: list[str] = []
    for tok in token_re.findall(text):
        low = tok.lower()
        if low in _MOCK_STOPWORDS or len(low) < 3:
            continue
        if low not in [s.lower() for s in seen]:
            seen.append(tok)
        if len(seen) >= 6:
            break
    entities = [
        {"name": tok.lower(), "label": tok.lower(), "attributes": [], "mentions": [tok]}
        for tok in seen
    ]
    relations = []
    for i in range(len(entities) - 1):
        subj, obj = seen[i], seen[i + 1]
        evidence = None
        s_pos, o_pos = text.find(subj), text.find(obj)
        if 0 <= s_pos < o_pos and (o_pos + len(obj)) - s_pos <= 80:
            evidence = text[s_pos:o_pos + len(obj)]
        relations.append({"subject": entities[i]["name"], "predicate": "related to",
                          "object": entities[i + 1]["name"], "evidence": evidence})
    return {"entities": entities, "relations": relations}
