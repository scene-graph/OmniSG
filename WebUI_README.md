> [Back to the main README](README.md#web-demo)

# Web demo

The web demo parses text, images, videos, 3D scenes, and RGB-D sequences in the browser. It shows each
pipeline step while it runs, then the grounded input next to the interactive scene graph and the JSON.

![OmniSG web demo](assets/omnisg_webui_long.png)

## Launch

```bash
conda activate omnisg
omnisg serve                                # -> http://127.0.0.1:8230
omnisg serve --host 0.0.0.0 --port 8230     # make it reachable from other machines
```

On a remote GPU server, either start it with `--host 0.0.0.0` or forward the port over SSH:
`ssh -L 8230:localhost:8230 <server>`, then open http://127.0.0.1:8230 locally.

Image, video, and 3D grounding need the SAM weights (`omnisg models download sam3 sam2`). Without an
API key you can still try the whole interface with the offline `mock` model.

## Parsing an input

The same steps apply to every modality:

1. **Model**: choose the VLM in the `MODEL` drop-down of the top bar.
2. **Modality**: choose the tab on the Input card: Text, Image, Video, 3D, or RGB-D.
3. **Pipeline options** (image, video, 3D, RGB-D): `PIPELINE`, `GROUNDING`, `RELATIONS`, and `3D SEG`.
   The defaults reproduce the paper; see [Choosing the options](#choosing-the-options) for when to
   change them.
4. **Input**: paste text, or drop or choose a file. Sample inputs in `examples/` appear as buttons
   below the input box.
5. Click **Parse**. The *Pipeline* card lists each step with its number of outputs and failures.
6. **Results**: the grounded input on the left, the scene graph on the right, and the JSON below.

Controls of the result view:

- Hovering or clicking a node or an edge highlights its grounding in the input, and the other way round.
- **label / raw**: switch between the normalized names (`label`, `predicate`) and the free-form names
  produced by the model (`raw_label`, `raw_predicate`; for text, the source span).
- **Re-layout** recomputes the graph layout; **Download JSON** saves the scene graph.

## Modalities

| Tab | Input | Result view |
|---|---|---|
| Text | any descriptive text | entities and relations, each linked to the character span that supports it |
| Image | `.jpg`, `.png`, ... | boxes and masks on the image |
| Video | `.mp4`, ... | video player with per-frame tracks and a timeline of objects and relations |
| 3D | colored mesh or point cloud (`.ply`, `.pcd`, `.npy`, `.npz`) | 3D viewer with the instances highlighted |
| RGB-D | a `.zip` of aligned RGB and depth frames with `camera.json`, intrinsics, and metric camera poses | the reconstructed scene, then the same 3D view |

## Choosing the options

The option rows below the input box depend on the tab and on the pipeline. Text has no options.

| Option | Shown for | Choices (default in bold) |
|---|---|---|
| `PIPELINE` | Image, Video, 3D, RGB-D | **Node-first**, Triple-first · original |
| `GROUNDING` | Image, Video | Image: VLM bbox, SAM 2.1 fine mask, **SAM 3 concept segmentation**. Video: VLM boxes, **SAM 2 seeds + dense tracking**, SAM 3 mask seeds + dense tracking |
| `RELATIONS` | Node-first only | **VLM** (optionally with a separate relation model), Relate-Anything (experimental) |
| `3D SEG` | 3D and RGB-D with Triple-first only | **auto**, GT annotations, SAM 3 multi-view, geometric clustering |

Grounding choices whose weights are missing are greyed out as "not ready"; the tooltip gives the
`omnisg models download ...` command.

### PIPELINE: Node-first or Triple-first

| | **Node-first** (default) | **Triple-first · original** |
|---|---|---|
| How it works | The VLM first lists the objects; each object is grounded on its own (SAM 3); extra discovery rounds look for missed objects; then candidate pairs of grounded objects are shown to the VLM, which judges their relations. | The VLM writes (subject, predicate, object) triples in one pass; the objects named in them are then grounded and the relations refined. |
| Strengths | Many more correct objects and relations, small objects included; every relation connects two grounded instances. On the 50 paper images it found 865 correct end-to-end triples against 470 for Triple-first. | Fewer VLM calls, so faster and cheaper; enough for a quick look at the main relations. |
| Weaknesses | More VLM calls (one per batch of pairs), so slower and costlier. | Objects appear only when the VLM mentions them in a relation; duplicate or missed objects are common. |
| Use it for | Normal use and anything you want to evaluate or compare with the paper. | Quick previews, a baseline, or a slow/expensive model. |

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
- **RGB-D**: Node-first fuses the posed frames into a mesh (TSDF) and then runs the 3D Node-first
  pipeline; it needs metric camera poses. Triple-first · original back-projects a few frames into a point
  cloud and runs the original 3D route.

### GROUNDING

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

### RELATIONS (Node-first)

- **VLM** (default): the VLM judges each candidate pair from a crop that shows both objects. The second
  drop-down can pick a **different model for relations only**, e.g. a stronger model for relations and a
  cheaper one for object discovery. It must support vision; *Use main model* keeps the top-bar model.
- **Relate-Anything** (experimental, not used in the paper): a dedicated relation model with a fixed
  predicate vocabulary. It needs its own Python ≥ 3.12 runtime with the `relsgg` package and a checkpoint
  at `.cache/relateanything/relsgg-vits16plus/model.pth`; with the standard installation, choose VLM.

### 3D SEG (Triple-first · original)

- **auto** (default): GT annotations if the scan has them, otherwise SAM 3, otherwise geometric.
- **GT annotations**: per-vertex object IDs from 3RScan; an upper bound that isolates naming and
  relations from segmentation errors.
- **SAM 3 multi-view**: SAM 3 segments the rendered views and the masks are fused across views.
- **Geometric clustering**: floor removal and DBSCAN clustering; no model, fastest, coarse instances.

### Recommended settings

| Goal | Settings |
|---|---|
| Best quality / paper setting | Node-first + SAM 3 (image) or SAM 2 seeds (video) + VLM relations |
| No GPU or no SAM weights | Node-first + VLM bbox / VLM boxes |
| Fast preview | Triple-first + VLM bbox |
| Try the interface offline | `mock` model, any options |
| 3D upper-bound study on 3RScan | 3D tab, Triple-first · original + GT annotations |

Video and 3D parsing take several minutes, depending on the length of the video or the size of the
scene and on the VLM.

## Adding and configuring models

Open **API** in the top bar:

1. For a built-in model (e.g. `gpt-5.6-luna`), enter the API key and, for a proxy, the `base_url`,
   then click **Test**.
2. Click **+ Add model** to register any OpenAI-compatible endpoint: a name, the `model_id`, the
   `base_url`, an optional key, and the **vision** checkbox (needed for image, video, and 3D). This is
   also how local servers (vLLM, LMDeploy, SGLang, Ollama) are added; see
   [Local models](README.md#local-models-vllm--lmdeploy--sglang--ollama).
3. The model appears in the `MODEL` drop-down at once and is also available to the CLI and the Python API.

These settings are saved in `configs/models.local.yaml` (git-ignored).

## Other pages

- **Evaluation** (top bar): compares a predicted scene graph with a reference graph in the same JSON
  format, with the SGDet, SGCls, PredCls, and triplet-only protocols (Recall@K, mean Recall@K, and node,
  predicate, and grounding scores). The paper itself uses human judgment instead of these recall metrics
  (see [paper_README.md](paper_README.md)).
- **API Docs** (top bar, `/api.html`): the reference of the CLI, the Python API, and the configuration keys; the same content is in [api_README.md](api_README.md).
