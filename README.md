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

OmniSG is a **training-free** parser that produces **grounded, open-vocabulary scene graphs** for
**images, videos, and 3D scenes**, and also accepts **text** and **calibrated RGB-D** input.
Its *Node-First* parsing lets a vision-language model (VLM) discover the objects, grounds them as
instances with SAM 3, and then has the VLM judge relations pair by pair. Videos and 3D scenes reuse
the same image core: keyframe instances are linked into tracks (SAM 2.1), and masks from rendered
views are fused into 3D instances.

This repository contains the code, the frozen configurations, and the sample lists used in the paper
*OmniSG: Omni-modal Scene Graph Parser*. The human annotations and model outputs are released
separately on Hugging Face (see [Data and annotations](#data-and-annotations)).

![OmniSG web interface](assets/omnisg_webui_long.png)

## Contents

- [Installation](#installation)
- [Quick start](#quick-start)
- [Reproducing the paper](#reproducing-the-paper)
- [Data and annotations](#data-and-annotations)
- [Configuration and models](#configuration-and-models)
- [Project layout](#project-layout)
- [License](#license)

## Installation

```bash
conda create -n omnisg python=3.10 && conda activate omnisg
pip install -e ".[image,video,pointcloud,rgbd,dev]"

# segmentation weights
omnisg models download sam3   # SAM 3 (gated on Hugging Face: accept the licence first, set HF_TOKEN) -> checkpoints/sam3
omnisg models download sam2   # SAM 2.1 Hiera-Large (video tracking)                                -> checkpoints/sam2

cp .env.example .env          # OPENAI_API_KEY=... (or any OpenAI-compatible endpoint, see below)
pytest -q                     # runs fully offline with the built-in mock model
```

`requirements/frozen-env.txt` lists the exact package versions of the environment used for the
paper (Python 3.10, PyTorch 2.7.1 + CUDA 12.8, transformers 5.16.1, open3d 0.19).

## Quick start

```bash
omnisg parse "A young girl feeds pigeons near the fountain."            # text
omnisg parse photo.jpg  --model gpt-5.6-luna                             # image
omnisg parse clip.mp4   --model gpt-5.6-luna                             # video (SAM 2.1 tracking)
omnisg parse scene.ply  --model gpt-5.6-luna                             # 3D mesh / point cloud
omnisg serve                                                             # web UI -> http://127.0.0.1:8230
```

```python
from omnisg import parse

graph = parse("photo.jpg", model="gpt-5.6-luna")      # modality is detected automatically
graph = parse("scene.ply", model="gpt-5.6-luna",
              config="configs/config.pointcloud-eval-triple-round.yaml")
print(graph.to_json())                                # unified SceneGraph JSON
```

Every modality returns the same schema: nodes (label, attributes, grounding) and directed edges
(predicate; time span for videos). Groundings are a box and mask for images, a track of per-frame
boxes and masks for videos, and a point set with an oriented bounding box for 3D scenes.

The built-in `mock` model runs every pipeline offline, which is useful for testing the installation.

## Reproducing the paper

All runs in the paper use `gpt-5.6-luna` (low reasoning effort) and the official SAM 3 weights.
VLM outputs vary between runs, so a re-run gives similar but not identical graphs.

### 1. Prepare the datasets

The datasets cannot be redistributed; download them from their official sources and place them under
`datasets/` (the input manifests in `data/manifests/` use these relative paths):

| Data | Where to put it | Samples used |
|---|---|---|
| [VG150](https://github.com/danfeiX/scene-graph-TF-release) test images | `datasets/VG150/images_test/<image_id>.jpg` | 50 images, `data/manifests/image/` |
| [PVSG](https://github.com/LilyDaytoy/OpenPVSG) validation videos (VidOR subset) | `datasets/PVSG/vidor/videos/<video_id>.mp4` | 10 videos, `data/manifests/video/` |
| [3RScan](https://github.com/WaldJohannaU/3RScan) scans + [3DSSG](https://3dssg.github.io/) | `datasets/3RScan/data/<scan_id>/` | 3 scenes |
| [ScanNet++](https://kaldir.vc.in.tum.de/scannetpp/) | `datasets/ScanNetPP/data/<scene_id>/` | 2 scenes |

The 3D inputs are built without any ground truth:

```bash
# 3RScan: vertex colours sampled from the texture, same vertex order as the original mesh
python scripts/prepare_3rscan_inputs.py --data datasets/3RScan/data --out datasets/3RScan_input \
    --manifest-root outputs/pc_inputs \
    10b17940-3938-2467-8a7a-958300ba83d3 4a9a43d2-7736-2874-874d-d0fad0570e19 ba6fdaaa-a4c1-2dca-8163-a52b18bf6b64
# ScanNet++: the input is the aligned mesh itself
for s in 45b0dac5e3 5ee7c22ba0; do
  mkdir -p datasets/ScanNetPP_input/$s
  ln -sf ../../ScanNetPP/data/$s/scans/mesh_aligned_0.05.ply datasets/ScanNetPP_input/$s/mesh.ply
done
```

### 2. Run the methods

Each row of Table 2 corresponds to one frozen configuration. The configurations are the files used in
the paper; the only change is that the SAM 3 checkpoint path is relative (`checkpoints/sam3`).
`configs/*.sha256` record their hashes.

```bash
RUN="python scripts/run_multimodal.py --model gpt-5.6-luna"
```

| Modality | Method (Table 2) | Command |
|---|---|---|
| Image | Direct | `$RUN --manifest data/manifests/image/vg150_50.json --config configs/config.image-gpt-direct-baseline.yaml --output-dir outputs/image/direct --request-timeout 120 --max-tokens 8192` |
| Image | Triple-First (VLM) | `$RUN --manifest data/manifests/image/vg150_50.json --config configs/config.image-triplet-first-baseline.yaml --output-dir outputs/image/triple_first_vlm` |
| Image | Triple-First (SAM3) | `$RUN --manifest data/manifests/image/vg150_50.json --config configs/config.image-triplet-first-sam3-baseline.yaml --output-dir outputs/image/triple_first_sam3` |
| Image | Node-First (VLM) | `$RUN --manifest data/manifests/image/vg150_50.json --config configs/config.image-node-first-vlm.yaml --output-dir outputs/image/node_first_vlm` |
| Image | Node-First (SAM3) | `python scripts/run_image_node_first_sam3_textonly.py --config configs/config.image-node-first-sam3-textonly.yaml --selected data/manifests/image/vg150_50_selected.json --out-dir outputs/image/node_first_sam3` |
| Video | Direct | `$RUN --manifest data/manifests/video/<video_id>.json --config configs/config.video-gpt-direct-baseline.yaml --output-dir outputs/video/direct --request-timeout 300 --max-tokens 16384` |
| Video | Node-First (SAM3) | `$RUN --manifest data/manifests/video/<video_id>.json --config configs/config.video-eval-sam3-textonly.yaml --output-dir outputs/video/node_first --max-calls-per-job 1200` |
| Video | w/o supplementary discovery | same as above with `configs/config.video-eval-sam3-textonly-sd0.yaml` |
| 3D | Direct | `$RUN --manifest data/manifests/pointcloud/<scene>.json --config configs/config.pointcloud-gpt-direct-baseline[-3dssg].yaml --output-dir outputs/3d/direct --request-timeout 300 --max-tokens 16384` |
| 3D | Node-First (SAM3) | `$RUN --manifest data/manifests/pointcloud/<scene>.json --config configs/config.pointcloud-eval-triple-round[-3dssg].yaml --output-dir outputs/3d/node_first --request-timeout 180 --max-tokens 8192 --max-calls-per-job 300` |
| 3D | w/o close-range and detail views | `python scripts/ablate_pc_rounds.py <node_first_run_dir> outputs/3d/r1only/<scene> --keep-rounds 1` |

Notes:

- For 3D scenes, use the `-3dssg` configuration for the three 3RScan/3DSSG scenes; it differs from the
  ScanNet++ configuration only in the renderer (`textured_uv`, because the 3RScan meshes are textured).
- The 3D discovery-view ablation is computed offline from the full Node-First run: it keeps only the
  SAM 3 observations of the six overview views and re-runs the 3D fusion with the cached VLM decisions
  (no new VLM calls). `scripts/match_pc_round_ablation.py` matches the resulting instances to the full
  run by observation provenance.
- Video visualizations: `scripts/export_video_boxes.py` and `scripts/export_video_masks.py`.

### 3. Image-text similarity analysis (Sec. 5.4)

- Objects, SigLIP2: `scripts/siglip2_threshold_analysis.py`
  (and `scripts/eval_node_siglip2.py` / `omnisg/eval/node_consistency/` for the scoring).
- Relations, RelCLIPScore with NegCLIP: `scripts/relclip_vg150_threshold.py`.

Both read the human labels of the Node-First (VLM) predictions from the released annotations.

### Sample selection

The evaluation samples were fixed before any run; `data/splits/` contains the resulting lists and
the scripts that produced them are in `scripts/`:

- 3DSSG scenes: `scripts/select_3dssg_eval_scenes.py` -> `data/splits/3dssg_scenes_seed42.csv`
- ScanNet++ scenes: `scripts/select_scannetpp_scenes.py` -> `data/splits/scannetpp_scenes_seed42.csv`
- PVSG videos: `scripts/select_pvsg_video10.py` (random draw, seed 42) and
  `scripts/pvsg_camera_shake.py` (annotation-free camera-shake score) ->
  `data/splits/pvsg_video_eval_set_20261111.csv`; candidate pool: `data/splits/pvsg_val_62_manifest.csv`
- VG150 images: `data/manifests/image/vg150_50_selected.json` records the seed-42 order, SHA-256 and
  dHash of each image.

## Data and annotations

The human judgments of every predicted object and relation, the predicted scene graphs of all compared
methods, and the scripts that recompute Table 2 are available on Hugging Face:
**[link will be added]**

## Configuration and models

- `configs/config.yaml` is the default configuration loaded by the CLI, the SDK and the web server.
  To reproduce a result from the paper, pass the corresponding frozen configuration instead (see above).
- `configs/models.yaml` is the model registry. API keys are read from `.env` (`${OPENAI_API_KEY}` etc.).
  Models added in the web UI are stored in `configs/models.local.yaml`, which is git-ignored.
- Any OpenAI-compatible server (vLLM, LMDeploy, SGLang, Ollama, or a proxy) can be added as a model:

```bash
vllm serve Qwen/Qwen2.5-VL-7B-Instruct --port 8000
# then add an entry to configs/models.yaml:
#   - name: qwen-vl-local
#     provider: openai_compat
#     base_url: http://localhost:8000/v1
#     model_id: Qwen/Qwen2.5-VL-7B-Instruct
#     capabilities: [text, vision]
omnisg parse photo.jpg --model qwen-vl-local
```

Image, video, and 3D pipelines require a model with `capabilities: [text, vision]`.

## Project layout

```
omnisg/
  core/         SceneGraph schema, modality detection, pipeline runner
  pipelines/    per-modality step graphs (YAML)
  operators/    image_* / video_* / pc_* / rgbd_* / text_* operators
                (image_node_first: Node-First image core; *_direct: Direct baselines)
  vision/       SAM 2.1 / SAM 3 backends, mesh rendering, view selection, RGB-D TSDF fusion
  llm/          model registry and OpenAI-compatible client (+ offline mock)
  eval/         evaluation utilities and the SigLIP2 node-consistency analysis
  server/       FastAPI backend of the web UI
  web_static/   web UI (no build step; vendored cytoscape.js and three.js)
configs/        default, frozen evaluation and baseline configurations
data/           evaluation sample lists and input manifests
scripts/        batch runners, sample selection, ablation, analysis and visualization tools
tests/          unit tests (offline)
```

## License

The code is released under the MIT License (see `LICENSE`). SAM 2.1 and SAM 3 weights are downloaded
separately under Meta's licences. The 3DSSG class and predicate vocabularies in `omnisg/resources/` and
`configs/dssg_predicates.json` follow the 3DSSG release. The vendored cytoscape.js and three.js keep
their MIT licences. VG150, PVSG, 3RScan/3DSSG and ScanNet++ are subject to their own terms of use and
are not included in this repository.

## Citation

```bibtex

@inproceedings{zhang2027omnisg,
  title     = {OmniSG: Omni-modal Scene Graph Parser},
  author    = {Zhang, Yue and Yan, Yixin and Wu, Shengqiong},
  booktitle = {AAAI 2027 Workshop on Geometric and Spatial Reasoning in Vision-Language Models (GSR-VLM)},
  year      = {2027}
}
```
