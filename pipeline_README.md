> [Back to the main README](README.md#web-demo) · [Web demo guide](WebUI_README.md)

# Pipelines and options

OmniSG offers two parsing pipelines (Node-first and Triple-first) and several grounding, relation, and
3D segmentation backends. This page explains what each choice does, when to use it, and how to select
it in the web demo, on the command line, and in Python. The defaults reproduce the paper.

- [Overview](#overview)
- [PIPELINE: Node-first or Triple-first](#pipeline-node-first-or-triple-first)
- [GROUNDING](#grounding)
- [RELATIONS (Node-first)](#relations-node-first)
- [3D SEG (Triple-first · original)](#3d-seg-triple-first--original)
- [Recommended settings](#recommended-settings)
- [Same options from the CLI and Python](#same-options-from-the-cli-and-python)

## Overview
The option rows below the input box depend on the tab and on the pipeline. Text has no options.

| Option | Shown for | Choices (default in bold) |
|---|---|---|
| `PIPELINE` | Image, Video, 3D, RGB-D | **Node-first**, Triple-first · original |
| `GROUNDING` | Image, Video | Image: VLM bbox, SAM 2.1 fine mask, **SAM 3 concept segmentation**. Video: VLM boxes, **SAM 2 seeds + dense tracking**, SAM 3 mask seeds + dense tracking |
| `RELATIONS` | Node-first only | **VLM** (optionally with a separate relation model), Relate-Anything (experimental) |
| `3D SEG` | 3D and RGB-D with Triple-first only | **auto**, GT annotations, SAM 3 multi-view, geometric clustering |

Grounding choices whose weights are missing are greyed out as "not ready"; the tooltip gives the
`omnisg models download ...` command.

## PIPELINE: Node-first or Triple-first

| | **Node-first** (default) | **Triple-first · original** |
|---|---|---|
| How it works | The VLM first lists the objects; each object is grounded on its own (SAM 3); extra discovery rounds look for missed objects; then candidate pairs of grounded objects are shown to the VLM, which judges their relations. | The VLM writes (subject, predicate, object) triples in one pass; the objects named in them are then grounded and the relations refined. |
| Strengths | Many more correct objects and relations, small objects included; every relation connects two grounded instances. On the 50 paper images it found 865 correct end-to-end triples against 470 for Triple-first. | Fewer VLM calls, so faster and cheaper; enough for a quick look at the main relations. |
| Weaknesses | More VLM calls (one per batch of pairs), so slower and costlier. | Objects appear only when the VLM mentions them in a relation; duplicate or missed objects are common. |
| Use it for | Normal use and anything you want to evaluate or compare with the paper. | Quick previews, a baseline, or a slow/expensive model. |

On `examples/images/dog-park.jpg`, Triple-first returns the dog and the floor; Node-first finds the
smaller objects around it and the relations between them (recordings sped up):

| Node-first (default) | Triple-first |
|---|---|
| ![Node-first run on dog-park.jpg](assets/omnisg_demo_node_first.gif) | ![Triple-first run on dog-park.jpg](assets/omnisg_demo_triple_first.gif) |

Per modality:

- **Image**: as above.
- **Video**: Node-first runs the image Node-first pipeline on every keyframe, links the objects into
  tracks with SAM 2.1, and keeps the time spans of objects and relations. Triple-first runs per-keyframe
  triple extraction before the same tracking and aggregation (the original route).
- **3D**: Node-first is the paper's pipeline: the scene is rendered into 14 views, the VLM discovers
  objects in three rounds, SAM 3 segments them in every view, the masks are fused into 3D instances, and
  the VLM judges relations of nearby pairs from views chosen for each pair. Triple-first · original first
  splits the scene into instances (`3D SEG`), names each instance by VLM voting over several views, and
  derives 3DSSG-style spatial predicates (on, close by, bigger than, ...) from the geometry. Use it for
  geometry-based relations, or with `GT annotations` to study an upper bound on 3RScan scans.
  Node-first needs a triangle mesh (e.g. a `.ply` with faces) and the SAM 3 weights; for a point cloud
  without faces (`.pcd`, `.npy`, or a `.ply` with vertices only) use Triple-first · original. The CLI and
  Python API switch to it automatically in these cases and print a message.
- **RGB-D**: Node-first fuses the posed frames into a mesh (TSDF) and then runs the 3D Node-first
  pipeline; it needs metric camera poses. Triple-first · original back-projects a few frames into a point
  cloud and runs the original 3D route.

## GROUNDING

- **Image**
  - *SAM 3 concept segmentation* (default, paper): SAM 3 segments each object from its label; best masks.
  - *SAM 2.1 fine mask*: the VLM gives a box and SAM 2.1 turns it into a mask.
  - *VLM bbox*: boxes from the VLM only; needs no local weights, but boxes are coarse and there are no
    masks.
- **Video** (with Node-first, keyframe objects are segmented by SAM 3 whenever a SAM option is selected)
  - *SAM 2 seeds + dense tracking* (default) and *SAM 3 mask seeds + dense tracking*: keyframe masks are
    propagated by SAM 2.1 to every frame. With Triple-first, the SAM 3 option gives whole-object seeds,
    avoiding the part/whole ambiguity of point prompts.
  - *VLM boxes*: no local model; objects get boxes on keyframes only, without dense tracks.

With the `mock` model, video grounding falls back to VLM boxes.

## RELATIONS (Node-first)

- **VLM** (default): the VLM judges each candidate pair from a crop that shows both objects. The second
  drop-down can pick a **different model for relations only**, e.g. a stronger model for relations and a
  cheaper one for object discovery. It must support vision; *Use main model* keeps the top-bar model.
- **Relate-Anything** (experimental, not used in the paper): a dedicated relation model with a fixed
  predicate vocabulary. It needs its own Python ≥ 3.12 runtime with the `relsgg` package and a checkpoint
  at `.cache/relateanything/relsgg-vits16plus/model.pth`; with the standard installation, choose VLM.

## 3D SEG (Triple-first · original)

- **auto** (default): GT annotations if the scan has them, otherwise SAM 3, otherwise geometric.
- **GT annotations**: per-vertex object IDs from 3RScan; an upper bound that isolates naming and
  relations from segmentation errors.
- **SAM 3 multi-view**: SAM 3 segments the rendered views and the masks are fused across views.
- **Geometric clustering**: floor removal and DBSCAN clustering; no model, fastest, coarse instances.

## Recommended settings

| Goal | Settings |
|---|---|
| Best quality / paper setting | Node-first + SAM 3 (image) or SAM 2 seeds (video) + VLM relations |
| No GPU or no SAM weights | Node-first + VLM bbox / VLM boxes |
| Fast preview | Triple-first + VLM bbox |
| Try the interface offline | `mock` model, any options |
| 3D upper-bound study on 3RScan | 3D tab, Triple-first · original + GT annotations |

Video and 3D parsing take several minutes, depending on the length of the video or the size of the
scene and on the VLM.

## Same options from the CLI and Python

The web options are shortcuts for configuration keys. On the command line, put the keys in a YAML file
and pass it with `--config`; in Python, pass the file path or a dict to `parse(config=...)`. A dict is
used as it is (it is not merged with `configs/config.yaml`), so start from a full configuration:

```python
import yaml
from omnisg import parse

cfg = yaml.safe_load(open("configs/config.yaml"))
cfg["image"]["pipeline_mode"] = "triplet_first"          # PIPELINE = Triple-first
graph = parse("photo.jpg", model="gpt-5.6-luna", config=cfg)
```

| Web option | Configuration keys |
|---|---|
| PIPELINE (image) | `image.pipeline_mode`: `node_first_pairwise` (Node-first) or `triplet_first` |
| PIPELINE (video) | `video.pipeline_mode`: `node_first` or `triplet_first` |
| PIPELINE (3D) | `pointcloud.pipeline_mode`: `node_first` (default; settings read from `pointcloud.node_first_config`, identical to the paper) or `original` |
| PIPELINE (RGB-D) | `rgbd.pipeline_mode`: `node_first` (default; same 3D settings) or `original` |
| GROUNDING (image, Node-first) | SAM 3: `image.node_first.sam3_grounding.enabled: true` (default; falls back to VLM boxes without the SAM 3 weights or with the `mock` model); SAM 2.1: `enabled: false` and `image.node_first.mask_backend: sam2`; VLM bbox: `enabled: false` |
| GROUNDING (image, Triple-first) | `operators.image.ground`: `sam3_cascade`, `sam2_box_ground`, or `vlm_box_ground` |
| GROUNDING (video) | `video.ground`: `sam2`, `sam3`, or `vlm`; for VLM boxes with Node-first also set `video.sam3_grounding.enabled: false` |
| RELATIONS (image, video) | `image.node_first.edge_prediction.backend`: `vlm` or `relate_anything`; relation model: `image.node_first.edge_prediction.model: <registry name>` |
| RELATIONS (3D, RGB-D) | `pointcloud.relationship_prediction.method`: `physical_view_vlm` or `physical_view_relate_anything`; relation model: `pointcloud.relationship_prediction.model` |
| 3D SEG | `pointcloud.seg`: `auto`, `gt`, `sam3`, or `geometric` |

All configuration keys are listed in [api_README.md](api_README.md#5--configuration-reference).
