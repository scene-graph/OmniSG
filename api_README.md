> [Back to the main README](README.md#quick-start)

# API Usage

Detailed usage of OmniSG outside the web UI: install, CLI, Python SDK, model selection, and the
configuration reference. This mirrors the in-app **API Docs** page (`http://127.0.0.1:8230/api.html`).
The web UI, CLI, and SDK share one implementation, so results match across all three.

## 1 · Install

```bash
# Environment (Python 3.10+)
conda create -n omnisg python=3.10 && conda activate omnisg
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128   # match your CUDA
pip install -e ".[image,video,pointcloud,rgbd]"   # text-only needs no extras

# Model keys: copy the template and fill it in (.env is loaded automatically)
cp .env.example .env             # OPENAI_API_KEY / DASHSCOPE_API_KEY / HF_TOKEN

# Local segmentation weights
omnisg models download sam3      # SAM 3   -> checkpoints/sam3 (accept the licence on HF + HF_TOKEN)
omnisg models download sam2      # SAM 2.1 -> checkpoints/sam2 (video tracking)

# Start the web demo
omnisg serve                     # -> http://127.0.0.1:8230
```

## 2 · CLI commands

| Command | Purpose |
|---|---|
| `omnisg parse <input>` | Parse text / image / video / 3D scene / RGB-D sequence into scene graph JSON |
| `omnisg node-first <image>` | Run the image Node-First pipeline stage by stage, keeping every intermediate artifact |
| `omnisg eval <pred> <gt>` | Recall-style evaluation against a reference graph (four protocols, R@K / ng-R@K / mR@K / Top-K) |
| `omnisg map-vocab <pred>` | Map open-vocabulary labels and predicates to a fixed vocabulary (sentence-embedding similarity) |
| `omnisg serve` | Start the web demo (`--host`, `--port`, default 8230) |
| `omnisg models` | List the model registry; `omnisg models download sam3 sam2` downloads weights |
| `omnisg config` | Configure a model's API key / base_url and test connectivity |

```bash
# Parse --------------------------------------------------------------
omnisg parse "A young girl is feeding pigeons in the park." --model gpt-5.6-luna
omnisg parse photo.jpg -o out.json --model gpt-5.6-luna
omnisg parse scene.ply -o scene.json --model gpt-5.6-luna      # 3D Node-first (default)
omnisg parse photo.jpg --config configs/config.image-triplet-first-sam3-baseline.yaml   # another config
#   --model     name from the model registry (configs/models.yaml); default: the registry's `default:`
#   --modality  text | image | video | pointcloud | rgbd (auto-detected by default)
#   --config    config YAML (default: configs/config.yaml)
#   -o          output JSON path (prints to stdout by default)

# Node-First image pipeline with artifacts / resume ----------------------
omnisg node-first photo.jpg --model gpt-5.6-luna --run-dir runs/photo -o photo.json
omnisg node-first photo.jpg --resume-from runs/photo --force-stage edge_prediction
#   --stop-after / --force-stage  node_discovery | grounding | supplemental_discovery | reconciliation |
#                                 pair_proposal | pair_visualization | edge_prediction |
#                                 edge_validation | graph_assembly
#   --mock                        deterministic offline provider

# Evaluation ----------------------------------------------------------
omnisg eval pred.json gt.json                                 # all protocols x all metrics
omnisg eval pred.json gt.json --protocols sgdet,predcls --ks 20,50,100
omnisg eval pred.json gt.json --match closed --vocab vocab.json --iou 0.5
omnisg eval pred.json gt.json --report report.md              # .json / .md / .csv by extension
#   --protocols        phrase,sgdet,sgcls,predcls (all by default)
#   --triplet-metrics  recall,ng_recall,mean_recall,topk_accuracy
#   --other-metrics    predicate,nodes,grounding,none
#   --match            closed | exact | synset | soft
#   --vocab            closed vocabulary {"labels": [...], "predicates": [...]}

# Model config --------------------------------------------------------
omnisg config                                                 # status of all models
omnisg config gpt-5.6-luna --key sk-xxx --test                # set the API key and test connectivity
omnisg config gpt-5.6-luna --base-url https://my-proxy.com/v1 # third-party proxy / local endpoint
```

The paper does not use `omnisg eval`: open-vocabulary outputs were judged by humans instead
(see [paper_README.md](paper_README.md)). The recall protocols are provided for comparison with
closed-vocabulary work.

## 3 · Python SDK

```python
from omnisg import parse

# Parse: auto-detects the modality and runs the matching pipeline
graph = parse("A young girl is feeding pigeons in the park.", model="gpt-5.6-luna")
graph = parse("scene.ply", model="gpt-5.6-luna")                   # 3D Node-first (default)
graph = parse("photo.jpg", model="gpt-5.6-luna",
              config="configs/config.image-triplet-first-sam3-baseline.yaml")   # yaml path or dict

graph.nodes, graph.edges          # pydantic objects
graph.to_json("out.json")         # unified SceneGraph JSON (shared by the web UI and evaluation)

# Progress callback (the web UI uses the same hook)
graph = parse("clip.mp4", model="gpt-5.6-luna", on_step=lambda ctx, step: print(step))

# Evaluation: same implementation as the web page and the CLI
from omnisg.eval import evaluate, report_to_markdown
report = evaluate("pred.json", "gt.json", protocols=["sgdet", "predcls"],
                  match="synset", ks=[20, 50, 100], iou_threshold=0.5)
print(report_to_markdown(report))

# Dataset converters to the unified format
from omnisg.eval.converters import vg150_to_graphs, gqa_to_graphs, dssg_to_graph
```

## 4 · Choosing a model

One registry serves the web drop-down, the CLI, and the SDK: a model registered once is addressable by
name everywhere.

```bash
# Models come from configs/models.yaml (built-ins) plus models added in the web API panel
# ("+ Add model", saved to configs/models.local.yaml).
omnisg models                      # name / capabilities / default
omnisg config                      # key and base_url status per model

omnisg parse photo.jpg --model gpt-5.6-luna      # cloud API
omnisg parse clip.mp4  --model qwen-vl-local     # local vLLM / LMDeploy / SGLang / Ollama
omnisg parse photo.jpg                           # no --model: the registry default (mock out of the box)

omnisg config qwen-vl-local --test               # check the endpoint before a long job
```

To use a different registry file, set `OMNISG_MODELS=/path/to/models.yaml`.
Image / video / 3D pipelines need a model with the `vision` capability; text-only models are rejected
with a clear error. Setting up local servers is described in
[Local models](README.md#local-models-vllm--lmdeploy--sglang--ollama).

## 5 · Configuration reference

Any key can be set in a YAML file passed with `--config` / `parse(config=...)`; `configs/config.yaml`
is used when none is given. The frozen configurations of the paper are `configs/config.*-eval-*.yaml`,
`configs/config.image-*.yaml`, and `configs/config.*-gpt-direct-baseline.yaml`.

When to use which pipeline or backend is explained in [pipeline_README.md](pipeline_README.md).

### `configs/config.yaml`: pipeline behavior

**Image (`image.*`)**

| Key | Default | Meaning |
|---|---|---|
| `pipeline_mode` | `node_first_pairwise` | `node_first_pairwise` (OmniSG) or `triplet_first` (baseline: VLM triples first, then grounding). |
| `node_first.sam3_grounding.enabled` | `true` | Ground discovered objects with SAM 3 masks (text prompt = the object label). `false` keeps VLM boxes, which need no local weights. Falls back to VLM boxes automatically when `checkpoints/sam3` is missing or the `mock` model is used. |
| `node_first.supplemental_discovery.max_rounds` | `2` | Extra discovery rounds after grounding (full-image audit + 2x2 tiles) to find missed objects. |
| `node_first.fine_naming.enabled` | `true` | Re-name each node from its final box (`raw_label`). |
| `node_first.pair_proposal.*` | `nearest_k: 2`, ... | Which object pairs are sent to relation judgment (nearest neighbors, extra neighbors for people and small objects). |
| `node_first.edge_prediction.batching.panels_per_call` | `4` | Pair panels per VLM call when judging relations. |
| `operators.image.ground` | `sam3_cascade` | Grounding operator of the Triple-First pipeline: `vlm_box_ground`, `sam2_box_ground`, or `sam3_cascade`. |

**Video (`video.*`)**

| Key | Default | Meaning |
|---|---|---|
| `pipeline_mode` | `node_first` | `node_first` (OmniSG) or `triplet_first`. |
| `sam3_grounding.enabled` | `true` | SAM 3 masks on keyframes; they seed SAM 2.1 tracking. Same automatic fallback as for images. |
| `ground` | `sam2` | Track seeding: `vlm` (sparse keyframe boxes only, no local model), `sam2`, or `sam3`. |
| `supplemental_discovery.max_rounds` | `1` | Supplemental discovery rounds per keyframe. |
| `max_frames` / `min_frames` / `seconds_per_keyframe` | `40` / `4` / `8` | Keyframe budget: `ceil(duration / 8 s)` clamped to [4, 40]. |
| `sampling` | `adaptive` | `adaptive` places keyframes where the scene changes; `uniform` spaces them evenly. |
| `gap_tolerance` | `1` | A relation missing from at most N keyframes is bridged instead of splitting its time span. |
| `propagate_stride` | `1` | SAM 2 tracks every N-th frame; the main speed knob. Raised automatically for long or high-resolution videos. |
| `mask_stride` | `1` | Store a mask every N-th tracked frame (boxes are stored every frame) to shrink the JSON. |

**3D scenes (`pointcloud.*`)**

| Key | Default | Meaning |
|---|---|---|
| `pipeline_mode` | `node_first` | `node_first` (OmniSG) or `original` (segment instances first, then name them; Triple-first in the web demo). |
| `node_first_config` | `configs/config.pointcloud-scannetpp-mainline.yaml` | With `node_first`, all settings of the run are read from this file (identical to the paper's frozen `config.pointcloud-eval-triple-round.yaml`: 14 views in three discovery rounds, SAM 3, fusion, VLM relations). Remove the key to use the `pointcloud.*` keys of the current file instead. The keys below apply to `original`, which is also used automatically when the input is a point cloud without triangle faces or the SAM 3 weights are missing. |
| `seg` | `auto` | Instance segmentation of the `original` pipeline: `gt`, `sam3`, or `geometric` (DBSCAN). |
| `ring_views` / `top_views` / `render_size` | `8` / `1` / `768` | Rendered views of the `original` pipeline. |
| `max_points` / `densify_points` | `400000` / `250000` | Downsampling cap; surface sampling of meshes for denser renders. |
| `close_by_dist` / `comparatives` / `semantic_relations` | `0.5` / `true` / `true` | Geometric relation settings (`close by` distance in metres, comparative predicates, VLM refinement of contact relations). |

**RGB-D (`rgbd.*`)**

| Key | Default | Meaning |
|---|---|---|
| `pipeline_mode` | `node_first` | `node_first` (TSDF mesh, then the 3D Node-first pipeline of `pointcloud.node_first_config`; needs camera poses) or `original` (back-projection). |
| `tsdf.voxel_size` / `tsdf.depth_trunc` | `0.02` / `5.0` | TSDF voxel size and maximum depth, in metres. |
| `max_frames` | `8` | Frames fused by the `original` pipeline. |

**Segmentation models (`sam2.*`, SAM 3 under each pipeline's `sam3_grounding`)**

| Key | Default | Meaning |
|---|---|---|
| `device` | `auto` | `auto` = cuda > mps > cpu. |
| `checkpoint_dir` | `checkpoints/sam2`, `checkpoints/sam3` | Where `omnisg models download` puts the weights. |

### `configs/models.yaml`: model registry

| Field | Meaning |
|---|---|
| `name` | Registry name shown in the MODEL drop-down and used by `--model`. |
| `provider` | `openai` (OpenAI API), `openai_compat` (any OpenAI-compatible endpoint: Qwen-VL, vLLM, LMDeploy, SGLang, Ollama, proxies), or `mock` (offline). |
| `model_id` | The model name sent to the endpoint (e.g. `gpt-5.6-luna`, `Qwen/Qwen2.5-VL-7B-Instruct`). |
| `base_url` | Endpoint root, e.g. `http://localhost:8000/v1` for a local server; omit for the provider default. |
| `api_key` | Usually an environment reference such as `${OPENAI_API_KEY}` (resolved from `.env`); omit for local servers. |
| `capabilities` | `[text]` or `[text, vision]`; image / video / 3D need `vision`. |
| `default` | Top-level key naming the model used when none is given. |

### `.env`: secrets

`OPENAI_API_KEY`, `DASHSCOPE_API_KEY` (whatever the registry references), and `HF_TOKEN` (once, to
download the gated SAM 3 weights). Loaded automatically; never commit it.

> Settings written by the web API panel and `omnisg config` are stored in `configs/models.local.yaml`
> (may contain plaintext keys, git-ignored) and take precedence over `models.yaml`.
