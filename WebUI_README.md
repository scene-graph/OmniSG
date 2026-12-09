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
3. **Pipeline options** (image, video, 3D):
   - `PIPELINE`: **Node-first** (default, the pipeline of the paper) or Triple-first.
   - `GROUNDING` (image and video): the grounding backend. *SAM 3 concept segmentation* is the default
     when the SAM 3 weights are installed; *VLM boxes* needs no local weights. Options whose weights are
     missing are shown as "not ready".
   - `RELATIONS` (Node-first): the relation backend (VLM) and, optionally, a different VLM used only for
     relation judgment.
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

For 3D scenes, Node-first is the pipeline of the paper: the scene is rendered into up to 14 views, the
VLM discovers objects in three rounds, SAM 3 segments them in every view, and the masks are fused into 3D
instances. With Triple-first, a `SEGMENTATION` option selects how 3D instances are obtained (SAM 3,
geometric clustering, or ground-truth annotations when available).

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
