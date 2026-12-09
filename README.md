<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
    <img src="assets/logo.svg" alt="OmniSG" width="300">
  </picture>
</p>

<p align="center"><b>OmniSG: Omni-modal Scene Graph Parser</b></p>
<p align="center">
  <img alt="license" src="https://img.shields.io/badge/license-MIT-blue">
  <img alt="python" src="https://img.shields.io/badge/python-3.10%2B-blue">
  <img alt="platform" src="https://img.shields.io/badge/local-CUDA%20%7C%20Mac%20MPS%20%7C%20CPU-green">
</p>

OmniSG parses **text, images, videos, 3D scenes, and RGB-D sequences** into **grounded,
open-vocabulary scene graphs**, without any training. Give it an input and a vision-language model
(VLM); it returns one JSON scene graph whose objects are localized in the input: character spans for
text, boxes and masks for images, tracks over time for videos, and 3D point sets for scenes.

In its *Node-First* parsing, the VLM first discovers the objects, SAM 3 grounds them as instances,
and the VLM then judges the relation of each candidate pair. Videos and 3D scenes reuse this image
core: keyframe instances are linked into tracks with SAM 2.1, and masks from rendered views are fused
into 3D instances.

![OmniSG web demo](assets/omnisg_webui_long.png)

## Contents

1. [Installation and configuration](#1-installation-and-configuration)
2. [Quick start](#2-quick-start)
3. [Web demo](#3-web-demo)
4. [Local models: vLLM, LMDeploy, SGLang, Ollama](#4-local-models-vllm-lmdeploy-sglang-ollama)
5. [Paper: results, datasets, and evaluation](#5-paper-results-datasets-and-evaluation)

## 1. Installation and configuration

**Environment**

```bash
git clone https://github.com/ZoroZhang000/OmniSG.git && cd OmniSG
conda create -n omnisg python=3.10 && conda activate omnisg
pip install -e ".[image,video,pointcloud,rgbd]"
```

| Extra | Needed for |
|---|---|
| (none) | text, the web server, the offline `mock` model |
| `image` | PyTorch + transformers for SAM 2.1 / SAM 3 (images, videos, 3D) |
| `video` | frame extraction and tracking |
| `pointcloud` | mesh / point-cloud loading and rendering |
| `rgbd` | RGB-D fusion (open3d) |
| `dev` | tests (`pytest -q`) |

The exact package versions we used are in `requirements/frozen-env.txt`
(Python 3.10, PyTorch 2.7.1 + CUDA 12.8). OmniSG also runs on Mac (MPS) and CPU, more slowly.

**Segmentation weights**

```bash
omnisg models download sam3   # SAM 3 -> checkpoints/sam3 (gated: accept the licence on Hugging Face, set HF_TOKEN)
omnisg models download sam2   # SAM 2.1 Hiera-Large -> checkpoints/sam2 (video tracking)
```

**Model API**

OmniSG calls the VLM through an OpenAI-compatible API. Put your keys in `.env`:

```bash
cp .env.example .env          # then fill in OPENAI_API_KEY=... (and HF_TOKEN for SAM 3)
```

Models are listed in `configs/models.yaml` (GPT, Qwen-VL, a built-in offline `mock` model, and
templates for local servers). To set a key or an endpoint (e.g. a proxy) without editing files:

```bash
omnisg config                                            # list models and their status
omnisg config gpt-5.6-luna --key sk-... --test           # set a key and test the connection
omnisg config gpt-5.6-luna --base-url https://my-proxy/v1
```

These settings are saved in `configs/models.local.yaml`, which is git-ignored.
The `mock` model needs no key and runs every pipeline offline, which is a quick way to check the
installation.

## 2. Quick start

**Command line**

```bash
omnisg parse "A young girl feeds pigeons near the fountain."           # text
omnisg parse photo.jpg  --model gpt-5.6-luna -o photo_graph.json        # image
omnisg parse clip.mp4   --model gpt-5.6-luna -o clip_graph.json         # video
omnisg parse scene.ply  --model gpt-5.6-luna -o scene_graph.json        # 3D mesh or point cloud
```

The modality is detected from the input. Run `omnisg parse --help` for all options.

**Python**

```python
from omnisg import parse

graph = parse("photo.jpg", model="gpt-5.6-luna")

for node in graph.nodes:
    print(node.id, node.label, node.attributes)
for edge in graph.edges:
    print(edge.subject, edge.predicate, edge.object)

graph.to_json("photo_graph.json")
```

**Output**

Every modality returns the same schema:

```json
{
  "meta":  {"modality": "image", "model": "gpt-5.6-luna", "pipeline": ["node_first_discovery", "..."]},
  "nodes": [{"id": "n0", "label": "person", "attributes": ["standing"],
             "grounding": {"type": "image_region", "bbox": [x, y, w, h], "mask_rle": "<COCO RLE>"}}],
  "edges": [{"id": "e0", "subject": "n0", "predicate": "holds", "object": "n1"}]
}
```

Groundings are character spans for text, a box and mask for images, per-frame boxes and masks plus a
time span for videos, and a point set with an oriented bounding box for 3D scenes. Video edges also
carry the time span in which the relation holds.

A pipeline is chosen with a configuration file; `configs/config.yaml` is used by default:

```bash
omnisg parse scene.ply --model gpt-5.6-luna --config configs/config.pointcloud-eval-triple-round.yaml
```

## 3. Web demo

```bash
omnisg serve                       # -> http://127.0.0.1:8230
omnisg serve --host 0.0.0.0 --port 8230   # reachable from other machines (e.g. a GPU server)
```

Choose a model in the top bar, pick the input tab (Text / Image / Video / 3D / RGB-D), upload an input,
and click **Parse**. The page shows each pipeline step as it runs, then the grounded input next to the
interactive scene graph and the JSON. Clicking a node or an edge highlights its grounding.
An evaluation page and the API documentation are linked from the top bar.

See **[docs/WebUI.md](docs/WebUI.md)** for a walkthrough of every modality and of adding models in the UI.

## 4. Local models: vLLM, LMDeploy, SGLang, Ollama

Any server that speaks the OpenAI chat-completions API can be used as the VLM, without code changes.
Image, video, and 3D parsing need a model with vision input.

**1. Start a server**

```bash
# vLLM
vllm serve Qwen/Qwen2.5-VL-7B-Instruct --port 8000                       # -> http://localhost:8000/v1
# LMDeploy
lmdeploy serve api_server OpenGVLab/InternVL3-8B --server-port 23333      # -> http://localhost:23333/v1
# SGLang
python -m sglang.launch_server --model-path Qwen/Qwen2.5-VL-7B-Instruct --port 30000   # -> http://localhost:30000/v1
# Ollama
ollama pull qwen2.5vl:7b && ollama serve                                  # -> http://localhost:11434/v1
```

**2. Register it** in `configs/models.yaml` (commented templates are included in the file):

```yaml
  - name: qwen-vl-local
    provider: openai_compat
    base_url: http://localhost:8000/v1        # the endpoint printed above
    model_id: Qwen/Qwen2.5-VL-7B-Instruct      # the model name the server expects (Ollama: qwen2.5vl:7b)
    capabilities: [text, vision]              # vision is required for image / video / 3D
```

Local servers usually need no API key; omit `api_key`. You can also add the model in the web UI
(**API -> + Add model**), which saves it to `configs/models.local.yaml`.

**3. Use it**

```bash
omnisg config qwen-vl-local --test
omnisg parse photo.jpg --model qwen-vl-local
```

The paper uses `gpt-5.6-luna`; open models work through the same interface, but the quality of the
scene graphs depends on the model.

## 5. Paper: results, datasets, and evaluation

OmniSG is described in the paper *OmniSG: Omni-modal Scene Graph Parser*
(AAAI 2027 Workshop on Geometric and Spatial Reasoning in Vision-Language Models, GSR-VLM). Because recall against
fixed-vocabulary annotations cannot assess open-vocabulary outputs, every predicted object and relation
was judged by humans on 50 VG150 images, 10 PVSG videos, and five 3D scenes from 3DSSG and ScanNet++.
OmniSG finds the most correct end-to-end triples in all three modalities:

| Correct end-to-end triples | Images (VG150) | Videos (PVSG) | 3D scenes |
|---|---:|---:|---:|
| Direct VLM generation | 464 | 59 | 1 |
| Triple-First (SAM3) | 470 | – | – |
| **OmniSG (Node-First, SAM3)** | **865** | **380** | **55** |

The frozen configurations, sample lists, and commands to reproduce every result, the dataset
preparation, and the evaluation protocol are in **[docs/PAPER.md](docs/PAPER.md)**.
The human annotations and model outputs are released on Hugging Face (link in docs/PAPER.md).

## Project layout

```
omnisg/
  core/         SceneGraph schema, modality detection, pipeline runner
  pipelines/    per-modality step graphs (YAML)
  operators/    image_* / video_* / pc_* / rgbd_* / text_* operators
  vision/       SAM 2.1 / SAM 3 backends, mesh rendering, view selection, RGB-D fusion
  llm/          model registry and OpenAI-compatible client (+ offline mock)
  eval/         evaluation utilities
  server/       FastAPI backend of the web demo
  web_static/   web demo (no build step)
configs/        default, paper and baseline configurations; model registry
data/           evaluation sample lists and input manifests (paper)
scripts/        batch runners, sample selection, ablation and analysis tools
docs/           web demo guide, paper reproduction guide
tests/          unit tests (offline)
```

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
  year      = {2027}
}
```
