> [Back to the main README](README.md#paper-results)

# Paper: results, datasets, and evaluation

This page describes the experiments of the paper *OmniSG: Omni-modal Scene Graph Parser*
(AAAI 2027 Workshop on Geometric and Spatial Reasoning in Vision-Language Models, GSR-VLM): the
evaluation protocol, the samples, the results, and how to reproduce them with this repository.

- [Evaluation protocol](#evaluation-protocol)
- [Datasets and samples](#datasets-and-samples)
- [Results](#results)
- [Reproducing the results](#reproducing-the-results)
- [Annotations and model outputs](#annotations-and-model-outputs)

## Evaluation protocol

Recall against fixed-vocabulary annotations is ill-suited to open-vocabulary scene graphs: free-text
labels cannot be matched reliably to a fixed vocabulary, and the annotations are incomplete, so correct
predictions outside them earn no credit. Image-text similarity scores do not separate correct from
incorrect predictions either (Sec. 5.4 of the paper). We therefore judge **every prediction of every
method by hand** on the same samples, and report precision and the numbers of correct predictions.

- **Objects**: correct if the object exists, its label is correct, and its box or mask tightly covers a
  single object. A video track must be correct on every keyframe in which it appears. A 3D instance must
  cover one complete object, neither a fragment nor several merged objects. When several predictions
  refer to the same object, only the best-fitting one is correct.
- **Relations**: judged on their own; correct if the subject and object can be identified as two
  distinct objects and the predicate and its direction hold in the scene. In videos, the relation must
  hold on every keyframe of its time span.
- **End-to-end triples**: within each sample, an unordered object pair connected by predicted relations
  is a correct object pair if both objects are correct, and it yields one correct triple if at least one
  of its relations is correct.

Each prediction is labeled by one annotator and reviewed by a second. In total, 10,134 predictions were
judged (4,567 objects and 5,567 relations).

## Datasets and samples

| Modality | Source | Samples | Selection |
|---|---|---|---|
| Image | VG150 test split | 50 images | seed-42 shuffle of the test split, exact and near duplicates removed (SHA-256, dHash) |
| Video | PVSG validation split, VidOR subset | 10 videos (19-90 s, processed at 5 fps) | 4 drawn at random (seed 42); 6 with the lowest camera-shake score among the VidOR validation videos of at most 60 s |
| 3D | 3DSSG (3RScan) and ScanNet++ | 3 + 2 scenes | pre-selected with seed 42, stratified by room type |

The sample IDs are listed in `data/splits/` and `data/manifests/`:

- VG150: `data/manifests/image/vg150_50_selected.json` (order, SHA-256 and dHash of each image)
- PVSG: `data/splits/pvsg_video_eval_set_20261111.csv`; candidate pool `data/splits/pvsg_val_62_manifest.csv`;
  camera-shake scores `data/splits/pvsg_val_le60s_camera_shake.csv`
- 3DSSG: `data/splits/3dssg_scenes_seed42.csv`; ScanNet++: `data/splits/scannetpp_scenes_seed42.csv`

The selection scripts are `scripts/select_pvsg_video10.py`, `scripts/pvsg_camera_shake.py`,
`scripts/select_3dssg_eval_scenes.py`, and `scripts/select_scannetpp_scenes.py`.
Settings were tuned only on development data disjoint from these samples.

## Results

Human evaluation (Table 2 of the paper). Precision in %. The indented rows are object-discovery
ablations, for which only objects were judged.

| Method | Obj. pred. | Obj. correct | Obj. prec. | Rel. pred. | Rel. correct | Rel. prec. | Correct obj. pairs | Correct triples |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Images (50 VG150 images)** | | | | | | | | |
| Direct | 602 | 510 | 84.72 | 603 | 478 | 79.27 | 489 | 464 |
| Triple-First (VLM) | 577 | 473 | 81.98 | 588 | 457 | 77.72 | 502 | 445 |
| Triple-First (SAM3) | 555 | 506 | 91.17 | 591 | 485 | 82.06 | 527 | 470 |
| Node-First (VLM) | 875 | 506 | 57.83 | 1,273 | 900 | 70.70 | 502 | 430 |
| **Node-First (SAM3)** | 862 | **751** | 87.12 | 1,316 | **868** | 65.96 | **1,092** | **865** |
| **Videos (10 PVSG videos)** | | | | | | | | |
| Direct | 84 | 76 | 90.48 | 92 | 77 | 83.70 | 64 | 59 |
| **Node-First (SAM3)** | 373 | **301** | 80.70 | 812 | **494** | 60.84 | **544** | **380** |
| &nbsp;&nbsp;w/o supplementary discovery | 179 | 141 | 78.77 | – | – | – | – | – |
| **3D scenes (5 scenes)** | | | | | | | | |
| Direct | 64 | 3 | 4.69 | 83 | 42 | 50.60 | 1 | 1 |
| **Node-First (SAM3)** | 211 | **152** | 72.04 | 209 | **124** | 59.33 | **84** | **55** |
| &nbsp;&nbsp;w/o close-range and detail views | 185 | 128 | 69.19 | – | – | – | – | – |

Node-First (SAM3) is OmniSG. It finds the most correct objects, relations, and end-to-end triples in
every modality, at the cost of lower relation precision than one-pass generation on images and videos.

## Reproducing the results

All runs use `gpt-5.6-luna` (low reasoning effort) and the official SAM 3 weights. VLM outputs vary
between runs, so a re-run gives similar but not identical graphs.

### 1. Prepare the datasets

The datasets cannot be redistributed. Download them from their official sources and place them under
`datasets/`; the input manifests in `data/manifests/` use these relative paths:

| Data | Location |
|---|---|
| [VG150](https://github.com/danfeiX/scene-graph-TF-release) test images | `datasets/VG150/images_test/<image_id>.jpg` |
| [PVSG](https://github.com/LilyDaytoy/OpenPVSG) validation videos (VidOR subset) | `datasets/PVSG/vidor/videos/<video_id>.mp4` |
| [3RScan](https://github.com/WaldJohannaU/3RScan) scans with [3DSSG](https://3dssg.github.io/) | `datasets/3RScan/data/<scan_id>/` |
| [ScanNet++](https://kaldir.vc.in.tum.de/scannetpp/) | `datasets/ScanNetPP/data/<scene_id>/` |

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

Each row of the results table corresponds to one frozen configuration in `configs/`. These are the
files used in the paper; the only change is that the SAM 3 checkpoint path is relative
(`checkpoints/sam3`). `configs/*.sha256` record their hashes.

```bash
RUN="python scripts/run_multimodal.py --model gpt-5.6-luna"
```

| Modality | Method | Command |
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

- Use the `-3dssg` configuration for the three 3DSSG scenes. It differs from the ScanNet++
  configuration only in the renderer (`textured_uv`, because the 3RScan meshes are textured).
- The 3D discovery-view ablation is computed offline from the full Node-First run: it keeps only the
  SAM 3 observations of the six overview views and re-runs the 3D fusion with the cached VLM decisions,
  without new VLM calls. `scripts/match_pc_round_ablation.py` matches the resulting instances to the
  full run by observation provenance.
- Video visualizations: `scripts/export_video_boxes.py` and `scripts/export_video_masks.py`.

### 3. Image-text similarity analysis (Sec. 5.4)

- Objects, SigLIP2: `scripts/siglip2_threshold_analysis.py`, with the scoring in
  `scripts/eval_node_siglip2.py` and `omnisg/eval/node_consistency/`.
- Relations, RelCLIPScore with NegCLIP: `scripts/relclip_vg150_threshold.py`.

Both use the human labels of the Node-First (VLM) predictions from the released annotations.

## Annotations and model outputs

The human judgments of every predicted object and relation, the scene graphs of all compared methods,
and the script that recomputes the results table are released on Hugging Face:
**[zoro0209/omnisg-human-eval](https://huggingface.co/datasets/zoro0209/omnisg-human-eval)**. Its `scripts/recount_table2.py --check` recomputes
the table from the released judgments and checks every number against the paper.
