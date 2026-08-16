# API Usage

Detailed usage instructions for OmniSG outside the web UI: install, CLI, Python SDK, model selection, and the full configuration reference. This mirrors the in-app **API Docs** page (`http://127.0.0.1:8230/api.html`); Web, CLI, and SDK are driven by the same implementation, so results match across all three.

## 1 · Install

Conda environment + pip editable install. The text pipeline only needs an API key; local segmentation needs the `[image]` extras and downloaded weights.

```bash
# Environment (Python 3.10+)
conda create -n omnisg python=3.10 && conda activate omnisg
pip install -e ".[image]"        # [image] = torch/transformers (local SAM segmentation); skip for text-only

# Model keys: copy the template and fill it in (.env is loaded automatically)
cp .env.example .env             # OPENAI_API_KEY / DASHSCOPE_API_KEY / HF_TOKEN

# Local segmentation weights (optional, as needed)
omnisg models download sam2      # SAM 2.1 → checkpoints/sam2/ (~1.7GB)
omnisg models download sam3      # SAM 3   → checkpoints/sam3/ (~6.4GB, accept the license on HF + HF_TOKEN)

# Start the Web demo
omnisg serve                     # → http://127.0.0.1:8230
```

## 2 · CLI commands

Every capability works without the web UI.

| Command | Purpose |
|---|---|
| `omnisg parse <input>` | Parse text/images/videos/point clouds into scene graph JSON |
| `omnisg eval <pred> <gt>` | Evaluation (four protocols × R@K / No Graph Constraint / Mean Recall / Top@K Acc + other metrics) |
| `omnisg serve` | Start the Web demo (`--port`, default 8230) |
| `omnisg models` | List the model registry (keys shown masked) |
| `omnisg models download` | Download local segmentation weights (`sam2` / `sam3`) |
| `omnisg config` | Configure model API key / base_url / test connectivity |

```bash
# Parse --------------------------------------------------------------
omnisg parse "A young girl is feeding pigeons in the park." --model gpt-4o
omnisg parse photo.jpg -o out.json --model qwen2.5-vl-72b     # image → scene graph
omnisg parse notes.txt --config my.yaml                       # use a specific config file
#   --model    name from the model registry (configs/models.yaml)
#   --modality set the modality manually (auto-detected by default)
#   -o         output JSON path (prints to stdout by default)

# Evaluation ----------------------------------------------------------
omnisg eval pred.json gt.json                                 # default: all protocols × all metrics
omnisg eval pred.json gt.json --protocols sgdet,predcls --ks 10,50
omnisg eval pred.json gt.json --match closed --vocab vocab.json --iou 0.5
omnisg eval pred.json gt.json --report report.md              # .json/.md/.csv by extension
#   --protocols        sgdet,sgcls,predcls,phrase (all by default)
#   --triplet-metrics  recall,ng_recall,mean_recall,topk_accuracy
#   --other-metrics    predicate,nodes,grounding
#   --match            closed | exact | synset | soft
#   --ks / --iou       K values for Recall@K / IoU threshold for localization protocols
#   --vocab            closed-vocab vocabulary {"labels": [...], "predicates": [...]}

# Model config --------------------------------------------------------
omnisg config                                                 # show status of all models
omnisg config gpt-4o --key sk-xxx --test                      # set the API key and test connectivity
omnisg config gpt-4o --base-url https://my-proxy.com/v1       # third-party proxy / local endpoint
```

## 3 · Python SDK

Calls the core directly without HTTP; suited for batch processing and downstream integration.

```python
from omnisg import parse

# Parse: auto-detects the modality, auto-orchestrates the pipeline
graph = parse("A young girl is feeding pigeons in the park.", model="gpt-4o")
graph = parse("photo.jpg", model="qwen2.5-vl-72b")
graph = parse("photo.jpg", config={"operators": {"image": {"ground": "sam3_cascade"}}})

graph.nodes, graph.edges          # pydantic objects, structured access
graph.to_json("out.json")         # unified SceneGraph JSON (shared by evaluation/frontend)

# Evaluation: same implementation as Web / CLI
from omnisg.eval import evaluate, report_to_markdown
report = evaluate("pred.json", "gt.json",
                  protocols=["sgdet", "predcls"],   # or "all"
                  match="synset", ks=[20, 50, 100], iou_threshold=0.5)
print(report["protocols"]["sgdet"]["recall"]["50"])
print(report_to_markdown(report))

# Dataset conversion: GQA → unified format (write one converter per dataset, same pattern)
from omnisg.eval.converters import gqa_to_graphs
ids, graphs = gqa_to_graphs("datasets/GQA/val_sceneGraphs.json", sample=30)
```

## 4 · Choosing a model (CLI & SDK)

One registry serves the web dropdown, the CLI, and the SDK — a model registered once is addressable by name everywhere.

```bash
# Where models come from: configs/models.yaml (built-ins) + models added in the
# web ⚙ API panel ("+ Add model", persisted to configs/models.local.yaml).
# List every registered model (JSON: name / capabilities / default):
omnisg models
#   [{"name": "gpt-4o",        "capabilities": ["text", "vision"], "default": false},
#    {"name": "qwen-vl-local", "capabilities": ["text", "vision"], "default": false},
#    {"name": "mock",          "capabilities": ["text", "vision"], "default": true}]
# Key/base_url status per model: omnisg config

# CLI: pick a model with --model <registry name>; omit it to use the registry's
# `default:` entry (mock out of the box — switch it once you have a real model)
omnisg parse photo.jpg --model gpt-4o
omnisg parse clip.mp4  --model qwen-vl-local        # local vLLM, same syntax
omnisg parse scan.ply  --model qwen2.5-vl-72b

# Verify a model resolves and the endpoint answers before a long job:
omnisg config qwen-vl-local --test
```

```python
# SDK: the same registry names, via the model= parameter
from omnisg import parse

graph = parse("photo.jpg", model="gpt-4o")          # cloud API
graph = parse("clip.mp4",  model="qwen-vl-local")   # local vLLM / LMDeploy
graph = parse("notes.txt")                          # no model= → registry default

# Point at a different registry file entirely (e.g. per-project models):
#   env  OMNISG_MODELS=/path/to/models.yaml, or
#   parse(..., config={"registry": {...}})  with a full registry dict
```

> Image / video / 3D pipelines require a model with `vision` capability; text-only models are rejected with a clear error. Evaluation (`omnisg eval`) never calls a model. To serve a local model, see the templates in `configs/models.yaml` and the "Local models" section of the [README](README.md#local-models-vllm--lmdeploy--sglang--ollama).

## 5 · Configuration reference

Three files with distinct roles; all take effect hot (the next job uses the new values). Any key can also be passed per-call via `parse(config={...})` / `--config my.yaml`.

### `configs/config.yaml` — pipeline behavior

Every key, its default, and how to set it.

**Image pipeline**

| Key | Default | Meaning & how to set |
|---|---|---|
| `grounding_batch` | `false` | Localization call mode. `false` = one VLM call per entity (accurate, 4-way parallel); `true` = one call for all entities (cheaper, boxes may bleed between entities). Keep `false` unless API cost matters more than accuracy. |
| `refine_batch` | `false` | Relation refinement call mode. `false` = per-pair close-up crops (one call per relation, precise); `true` = whole image + all relations in one call. Same trade-off as above. |
| `operators.image.ground` | `sam3_cascade` | Image grounding operator: `vlm_box_ground` (bbox only, no local model), `sam2_box_ground` (VLM point + SAM 2.1 fine mask), `sam3_cascade` (SAM 3 concept segmentation, best masks; gated weights). The web GROUNDING dropdown overrides this per job. |

**Video pipeline (`video.*`)**

| Key | Default | Meaning & how to set |
|---|---|---|
| `ground` | `sam2` | Track seeding backend: `vlm` = sparse keyframe boxes only (no local model, fast); `sam2` = VLM point+box prompts seed SAM 2 dense tracking; `sam3` = SAM 3 concept masks seed SAM 2 tracking (best seed quality — no point-prompt part/whole ambiguity). |
| `max_frames` | `8` | Keyframe budget. More keyframes = finer temporal resolution for relations, linearly more VLM calls. 8 suits clips ≤ 1 min; raise to 12–16 for longer or fast-changing videos. |
| `sampling` | `adaptive` | `adaptive` places keyframes at equal quantiles of accumulated frame change (more frames where the scene changes); `uniform` = evenly spaced. |
| `gap_tolerance` | `1` | A relation missing from ≤ N intermediate keyframes (VLM misses) is bridged instead of splitting the time span. 0 = strict; 2 = very tolerant. |
| `propagate_stride` | `1` | SAM 2 tracks every Nth frame. The dominant cost knob: ~3–4 s per tracked frame on Apple MPS, so stride 3 cuts a 10-minute job to ~3 minutes with barely visible overlay difference at 5 fps footage. Auto-increased for long/high-res videos by a memory budget. |
| `mask_stride` | `1` | Store a mask every Nth tracked frame (bbox stored every frame). Raise to shrink result JSON for long videos. |
| `no_propagation` | unset | Set `true` to force sparse mode (equivalent to `ground: vlm`). |

**3D point-cloud pipeline (`pointcloud.*`)**

| Key | Default | Meaning & how to set |
|---|---|---|
| `seg` | `auto` | Instance segmentation backend: `gt` = per-vertex objectId annotations (3RScan; upper-bound mode), `sam3` = SAM 3 multi-view concept segmentation + cross-view fusion, `geometric` = floor slab + DBSCAN clustering (no model). `auto` picks gt > sam3 > geometric by availability. |
| `label_source` | `vlm` | `vlm` = multi-view crop voting with the VLM; `hint` = take names straight from segmentation hints (GT labels / SAM3 concepts), skipping the VLM — for upper-bound studies and offline runs. |
| `max_points` | `400000` | Deterministic downsampling cap. Above it, triangle faces are dropped (viewer falls back to point rendering). |
| `densify_points` | `250000` | When the input has triangle faces, surface-sample up to this many points (solider virtual-view renders → better SAM3/VLM recognition). |
| `ring_views` / `top_views` | `8` / `1` | Virtual camera count: high-elevation ring + top-down. More views = better multi-view voting, more SAM3/VLM calls. |
| `render_size` | `768` | Virtual view resolution in pixels. |
| `seg_views` | `5` | How many views SAM 3 segments per concept (plus the top view). |
| `sam3_score_threshold` | `0.35` | SAM 3 instance score cut-off on rendered views (renders score lower than photos, hence looser than the image pipeline's 0.5). |
| `label_votes` | `3` | Views voting on each instance's name. 1 = cheapest, 3 = robust to occluded views. |
| `close_by_dist` | `0.5` | Max gap (m) for a `close by` edge between non-structural objects. |
| `close_by_max_per_node` | `3` | Keep only the N nearest `close by` neighbors per object (display gating). Raise / relax when evaluating against dense GT like 3DSSG. |
| `comparatives` | `true` | Emit bigger/smaller, higher/lower, left/right/front/behind between support siblings. |
| `comparative_dist` | `1.5` | Max horizontal distance (m) between siblings for comparative/directional edges. |
| `semantic_relations` | `true` | Let the VLM refine contact relations into 3DSSG semantic predicates (lying on / hanging on / leaning against…). One call per contact edge. |
| `cluster_eps` / `cluster_min_points` | auto / `20` | Geometric-backend DBSCAN radius (defaults to ~1.2% of scene extent) and minimum cluster size. |

**Local segmentation models (`sam2.*` / `sam3.*`)**

| Key | Default | Meaning & how to set |
|---|---|---|
| `device` | `auto` | `auto` = cuda > mps > cpu; force `cpu` if GPU memory is tight. |
| `checkpoint_dir` | `checkpoints/sam2\|sam3` | Where `omnisg models download sam2\|sam3` puts the weights. Point elsewhere for a shared cache. |
| `sam3.score_threshold` | `0.5` | Instance quality cut-off for image-pipeline SAM 3 segmentation. |

### `configs/models.yaml` — model registry

Adding a model = adding one entry:

| Field | Meaning & how to set |
|---|---|
| `name` | Registry name shown in the MODEL dropdown and used by `--model`. |
| `provider` | `openai` (any OpenAI-compatible endpoint: GPT, Qwen-VL, vLLM/LMDeploy, proxies) or `mock` (offline demo). |
| `model_id` | The model name sent on the wire (e.g. `gpt-4o`, `qwen2.5-vl-72b-instruct`). |
| `base_url` | Endpoint root, e.g. `https://api.openai.com/v1`, a proxy URL, or a **local inference server** (vLLM / LMDeploy / SGLang / Ollama all speak the OpenAI protocol): `http://localhost:8000/v1`. Local endpoints usually need no api_key — leave it out. Omit base_url to use the provider default. |
| `api_key` | Usually an env reference like `${OPENAI_API_KEY}` (resolved from `.env`); never put literal keys here. |
| `capabilities` | `["text"]` or `["text", "vision"]` — image/video/3D pipelines require `vision`. |
| `default` | Top-level `default:` names the model used when none is specified. |

### `.env` — secrets

`OPENAI_API_KEY` / `DASHSCOPE_API_KEY` (whatever your registry references) and `HF_TOKEN` (needed once to download the gated SAM 3 weights). Loaded automatically; never commit to git.

> Per-model overrides written by the web "⚙ API" panel and `omnisg config` are stored in `configs/models.local.yaml` (contains plaintext keys, gitignored) and win over `models.yaml`.
