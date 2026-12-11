<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
    <img src="assets/logo.svg" alt="OmniSG" width="300">
  </picture>
</p>

<p align="center"><b>OmniSG: Omni-modal Scene Graph Parser</b></p>
<p align="center">
  <a href="https://arxiv.org/abs/2612.16466"><img alt="arXiv" src="https://img.shields.io/badge/arXiv-2612.16466-b31b1b"></a>
  <img alt="license" src="https://img.shields.io/badge/license-MIT-blue">
  <img alt="python" src="https://img.shields.io/badge/python-3.10%2B-blue">
  <img alt="platform" src="https://img.shields.io/badge/local-CUDA%20%7C%20Mac%20MPS%20%7C%20CPU-green">
  <a href="https://huggingface.co/datasets/zoro0209/omnisg-human-eval"><img alt="Hugging Face" src="https://img.shields.io/badge/%F0%9F%A4%97-Hugging%20Face-FFD21E"></a>
</p>


**OmniSG** is a training-free framework for **open-vocabulary scene graph generation** across multiple modalities, including **text, images, videos, 3D scenes, and RGB-D sequences**. Powered by vision-language models (VLMs), OmniSG extracts objects, attributes, and their relations through modality-specific processing pipelines, and represents them in a **unified scene graph format**. The generated graphs can be explored through an **interactive web interface** and exported as structured JSON. OmniSG supports OpenAI-compatible model APIs, including locally deployed VLMs, without requiring additional model training.

| Node-first (default) | Triple-first |
|---|---|
| ![Node-first run on dog-park.jpg](assets/omnisg_demo_node_first.gif) | ![Triple-first run on dog-park.jpg](assets/omnisg_demo_triple_first.gif) |

<p align="center">
  <em>The <a href="examples/images/dog-park.jpg">same image</a> parsed in the web demo with both pipelines (recordings sped up).</em>
</p>

---

## What it does

| Modality | Pipeline | Grounding |
|---|---|---|
| **Text** | LLM parse → span alignment → verification | character spans (incl. coreference) |
| **Image** | **Node-First**: VLM object discovery → **SAM 3** grounding → supplemental discovery → reconciliation → pair proposal → per-pair VLM relation judgment → validation | bbox + mask |
| **Video** | adaptive keyframes → Node-First on each keyframe → **SAM 2.1** dense propagation + track association → temporal aggregation (gap bridging) | per-frame bbox/mask tracks + time spans on nodes & edges |
| **3D scene** | multi-view mesh rendering (up to 14 views) → three-round VLM discovery → per-view SAM 3 masks → multi-view fusion into 3D instances → 3D pair proposal → VLM relation judgment | oriented bounding box + per-point instance indices |
| **RGB-D** | TSDF fusion of posed RGB-D frames into a mesh → the 3D pipeline | same as 3D |

Every modality outputs the same schema (`nodes / edges / groundings`), so visualization and
evaluation are shared. Nodes carry both a normalized `label` and the model's free-form `raw_label`;
edges likewise carry `predicate` and `raw_predicate`. Direct VLM generation and Triple-First
pipelines are included as baselines.

LLM/VLM calls go through an OpenAI-compatible model registry (GPT, Qwen-VL, vLLM, LMDeploy,
SGLang, Ollama, third-party proxies: one client covers them all). A built-in **`mock` provider runs
the entire stack offline**, so every pipeline, test, and web page works without an API key.

## Installation

```bash
git clone https://github.com/ZoroZhang000/OmniSG.git && cd OmniSG
conda create -n omnisg python=3.10 && conda activate omnisg
# install PyTorch for your CUDA version first (https://pytorch.org/get-started/locally/), e.g. CUDA 12.8:
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[image,video,pointcloud,rgbd]"   # drop extras you don't need; text needs none

# local segmentation weights (needed for image / video / 3D grounding)
omnisg models download sam3     # SAM 3 -> checkpoints/sam3 (gated HF repo: accept the licence, set HF_TOKEN)
omnisg models download sam2     # SAM 2.1 Hiera-Large -> checkpoints/sam2 (video tracking)

cp .env.example .env            # fill in OPENAI_API_KEY etc. (or skip and use the mock model)
```

| Extra | Needed for |
|---|---|
| (none) | text, the web server, the offline `mock` model |
| `image` | PyTorch + transformers for SAM 2.1 / SAM 3 (images, videos, 3D) |
| `video` | frame extraction and tracking |
| `pointcloud` | mesh / point-cloud loading and rendering |
| `rgbd` | RGB-D fusion (open3d) |
| `dev` | tests (`pytest -q`) |

Install PyTorch first: a plain `pip install` picks the newest PyTorch build, which may need a newer
NVIDIA driver than yours, and PyTorch then silently runs on the CPU. Check with
`python -c "import torch; print(torch.cuda.is_available())"`. The exact package versions we used are
in `requirements/frozen-env.txt` (Python 3.10, PyTorch 2.7.1 + CUDA 12.8). Mac (MPS) and CPU also
work, more slowly.

To set a key or an endpoint without editing files:

```bash
omnisg config                                         # list models and their status
omnisg config gpt-5.6-luna --key sk-... --test        # set a key and test the connection
omnisg config gpt-5.6-luna --base-url https://my-proxy/v1
```

## Quick start

### CLI

```bash
omnisg parse "A young girl feeds pigeons near the fountain."        # text
omnisg parse photo.jpg --model gpt-5.6-luna -o photo_graph.json     # image
omnisg parse clip.mp4  --model gpt-5.6-luna -o clip_graph.json      # video
omnisg parse scene.ply --model gpt-5.6-luna -o scene_graph.json    # 3D mesh or point cloud
omnisg parse photo.jpg --model mock                                 # offline smoke test
```

The modality is detected from the input (`--modality` overrides it). The default configuration
(`configs/config.yaml`) runs the same pipelines as the web demo and the paper: Node-first with SAM 3
grounding for images and videos, and the 3D Node-first pipeline for 3D meshes and RGB-D. Without the
SAM 3 weights, or with the `mock` model, images and videos fall back to VLM boxes; 3D inputs without
the SAM 3 weights, and point clouds without triangle faces, fall back to the original 3D pipeline.
A message on the terminal says when this happens.
Other pipelines and backends are explained in [pipeline_README.md](pipeline_README.md); the frozen
configurations of the paper are in `configs/` (see [paper_README.md](paper_README.md)).

### Python SDK

```python
from omnisg import parse

graph = parse("photo.jpg", model="gpt-5.6-luna")   # modality auto-detected
for edge in graph.edges:
    print(edge.subject, edge.predicate, edge.object)
graph.to_json("photo_graph.json")                  # unified SceneGraph JSON
```

### Output

```json
{
  "meta":  {"modality": "image", "model": "gpt-5.6-luna", "pipeline": ["node_first_discovery", "..."]},
  "nodes": [{"id": "n0", "label": "person", "attributes": ["standing"],
             "grounding": {"type": "image_region", "bbox": [x, y, w, h], "mask_rle": "<COCO RLE>"}}],
  "edges": [{"id": "e0", "subject": "n0", "predicate": "holds", "object": "n1"}]
}
```

The complete reference (every CLI command and flag, SDK parameter, model-selection recipe, and
configuration key) is in **[api_README.md](api_README.md)**, also served in-app at `/api.html`.

## Web demo

```bash
omnisg serve                               # -> http://127.0.0.1:8230
omnisg serve --host 0.0.0.0 --port 8230    # reachable from other machines (e.g. a GPU server)
```

The web UI has five input tabs (text / image / video / 3D / RGB-D), a live pipeline progress view, and
modality-native result views, all linked to the interactive graph. A step-by-step walkthrough (every
modality, model setup, evaluation page) is in **[WebUI_README.md](WebUI_README.md)**.

![OmniSG web demo](assets/omnisg_webui_long.png)

How to choose the pipeline (**Node-first** or **Triple-first**) and the grounding, relation, and 3D
segmentation backends, with recommended settings and the matching configuration keys, is explained in
**[pipeline_README.md](pipeline_README.md)**.

## Local models (vLLM / LMDeploy / SGLang / Ollama)

OmniSG talks to every LLM/VLM through one OpenAI-compatible client, so **any local inference server
that speaks the OpenAI protocol plugs in without code changes**.

```bash
# 1. serve a vision model locally, e.g.
vllm serve Qwen/Qwen2.5-VL-7B-Instruct --port 8000                                     # http://localhost:8000/v1
# or: lmdeploy serve api_server OpenGVLab/InternVL3-8B --server-port 23333              # http://localhost:23333/v1
# or: python -m sglang.launch_server --model-path Qwen/Qwen2.5-VL-7B-Instruct --port 30000   # http://localhost:30000/v1
# or: ollama pull qwen2.5vl:7b && ollama serve                                          # http://localhost:11434/v1

# 2. register it: either in the web UI (API -> "+ Add model": name / model_id /
#    base_url / key blank / vision checked), or as one entry in configs/models.yaml
#    (commented templates included):
#      - name: qwen-vl-local
#        provider: openai_compat
#        base_url: http://localhost:8000/v1
#        model_id: Qwen/Qwen2.5-VL-7B-Instruct
#        capabilities: [text, vision]

# 3. test it, then use it
omnisg config qwen-vl-local --test
omnisg parse photo.jpg --model qwen-vl-local
```

Notes:

- local endpoints usually need **no API key**: leave the field blank or omit it;
- image / video / 3D pipelines require `capabilities: [text, vision]`;
- models added in the web panel are saved in `configs/models.local.yaml` (git-ignored) and are
  available to the CLI and SDK too;
- the paper uses `gpt-5.6-luna`; open models work through the same interface, but the quality of the
  scene graphs depends on the model.

## Configuration

- `configs/config.yaml`: pipeline behavior, e.g. `image.pipeline_mode` (`node_first_pairwise` /
  `triplet_first`), `image.node_first.*` (discovery rounds, SAM 3 grounding, pair proposal),
  `video.*` (keyframe budget, SAM 3 seeding, `propagate_stride` to trade tracking density for speed),
  `pointcloud.*` (pipeline mode, rendered views, relation gating), `rgbd.*`.
- `configs/config.*.yaml`: the frozen configurations of the paper and the baselines.
- `configs/models.yaml`: model registry; add a model = add one entry
  (name / provider / base_url / model_id / api_key / capabilities). Keys resolve from `.env`.

## Paper results

OmniSG is described in *OmniSG: Omni-modal Scene Graph Parser* (AAAI 2027 Workshop on Geometric and
Spatial Reasoning in Vision-Language Models, GSR-VLM). Recall against fixed-vocabulary annotations
cannot assess open-vocabulary outputs, so every predicted object and relation was judged by humans on
50 VG150 images, 10 PVSG videos, and five 3D scenes from 3DSSG and ScanNet++:

| Correct end-to-end triples | Images (VG150) | Videos (PVSG) | 3D scenes |
|---|---:|---:|---:|
| Direct VLM generation | 464 | 59 | 1 |
| Triple-First (SAM 3) | 470 | – | – |
| **OmniSG (Node-First, SAM 3)** | **865** | **380** | **55** |

The full results, the evaluation protocol, the sample lists, and the commands to reproduce every row
are in **[paper_README.md](paper_README.md)**.

## Example data

The web demo's sample inputs ship in `examples/` (the same set as
[scene-graph/OmniSG](https://github.com/scene-graph/OmniSG)):

| Folder | Contents | Source |
|---|---|---|
| `examples/images/` | 7 images | COCO (`000000*.jpg`) and other photos |
| `examples/videos/` | 5 short clips + keyframes | VidOR-style clips |
| `examples/3D/` | 5 scans with textured meshes, plus the 3DSSG class / relationship lists | [3RScan](https://github.com/WaldJohannaU/3RScan) + [3DSSG](https://3dssg.github.io/) |
| `examples/eval/`, `examples/text_demo.txt` | evaluation sample, text demo | written for OmniSG |

These samples remain under their original licenses and terms of use; use them for research only.
The full datasets used in the paper are not included; fetch them yourself (preparation steps in
[paper_README.md](paper_README.md)):

- **Images**: [Visual Genome](https://homes.cs.washington.edu/~ranjay/visualgenome/) (VG150 split)
- **Videos**: [PVSG](https://github.com/LilyDaytoy/OpenPVSG)
- **3D**: [3RScan](https://github.com/WaldJohannaU/3RScan) + [3DSSG](https://3dssg.github.io/), and
  [ScanNet++](https://kaldir.vc.in.tum.de/scannetpp/)

Your own images, videos, and meshes work as they are; drop them into `examples/` to have them listed
as samples in the web UI.

## Project layout

```
omnisg/
  core/         SceneGraph schema, modality detection, pipeline runner
  pipelines/    per-modality step graphs (YAML, operators swappable per step)
  operators/    text_* / image_* / video_* / pc_* / rgbd_* pipeline operators
  vision/       SAM 2.1 / SAM 3 backends, mesh rendering, view selection, RGB-D fusion
  llm/          model registry and OpenAI-compatible client (+ offline mock)
  eval/         protocols, matchers, metrics
  server/       FastAPI backend of the web demo
  web_static/   no-build frontend (cytoscape + three.js, vendored)
configs/        default, paper, and baseline configurations; model registry
data/           evaluation sample lists and input manifests (paper)
scripts/        batch runners, sample selection, ablation and analysis tools
tests/          unit tests (offline)
```

## Updates

- [x] text · image · video · 3D · RGB-D parsing with the Node-First pipeline
- [x] web demo, local models (vLLM / LMDeploy / SGLang / Ollama)
- [x] paper configurations, sample lists, and reproduction scripts
- [ ] human annotations and model outputs on Hugging Face
- [ ] PyPI release, Dockerfile

## License

MIT (see `LICENSE`). SAM 2.1 and SAM 3 weights are downloaded separately under Meta's licences. The
3DSSG class and predicate vocabularies in `omnisg/resources/` and `configs/dssg_predicates.json` follow
the 3DSSG release. The vendored cytoscape.js and three.js keep their MIT licences.


## Citation

```bibtex
@inproceedings{zhang2027omnisg,
  title     = {OmniSG: Omni-modal Scene Graph Parser},
  author    = {Zhang, Yue and Yan, Yixin and Wu, Shengqiong},
  booktitle = {AAAI 2027 Workshop on Geometric and Spatial Reasoning in Vision-Language Models (GSR-VLM)},
  year      = {2027},
  url       = {https://arxiv.org/abs/2612.16466}
}
```
