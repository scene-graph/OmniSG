# Web Demo

The web UI has four input tabs (text / image / video / 3D), a live pipeline progress view, and modality-native result views: highlighted source spans, mask overlays, a video player with frame-following tracks + entity/relation timeline lanes, and a Three.js solid-mesh 3D viewer with instance highlighting — all linked to the interactive graph. Evaluation and API Docs pages are linked from the top bar.

## Launch

```bash
conda activate omnisg
omnisg serve                 # → http://127.0.0.1:8230
```

Optional but recommended for image/video/3D grounding:

```bash
omnisg models download sam2  # SAM 2.1 weights (~1.7 GB)
omnisg models download sam3  # SAM 3 weights (~6.4 GB, gated HF repo)
```

No API key is required to try the demo — the built-in `mock` model runs every pipeline offline.

## Parse

The same 6-step flow applies to every modality:

1. **Choose the model** — the `MODEL` dropdown in the top bar (default: `mock`).
2. **Choose the modality** — the Text / Image / Video / 3D tabs on the Input card.
3. **Provide the input** — paste text, or drop / choose a file.
4. **Or click a sample** — one click loads a bundled example (source attribution is shown under the chips).
5. **Click `Parse →`** — a live pipeline view shows each step (keyframing, grounding, labeling, …) as it runs.
6. **Read the results** — source view on the left, interactive graph on the right, raw JSON below.

Result views share a few controls:

- **label / raw** toggle (graph header) — switch node & edge names between the coarse class (`label`) and the free-form natural-language name (`raw_label` / `raw_predicate`).
- **Re-layout** — recompute the graph layout; **Download JSON** — export the unified SceneGraph (same format the Evaluation page consumes).
- Hovering / clicking a node or edge highlights its grounding in the source view, and vice versa.

### Text

![parse text](assets/images/parsing-text.png)

1. Type or paste any descriptive text (or click a sample).
2. Click `Parse →`.
3. Results: entities, relations, and **source spans** — each node/edge is anchored to the exact characters that support it (including coreference); hover a graph node to see its spans highlighted in the text.

### Choosing / adding a model

![add API](assets/images/add_api.png)

The default model is `mock` (offline, deterministic — good for trying the UI). To use a real model:

1. Open the **⚙ API** panel in the top bar.
2. Fill in the API key (and `base_url` for proxies) for a built-in entry (GPT / Qwen-VL), then **Test** the connection — settings persist in `configs/models.local.yaml` (git-ignored).
3. Or click **+ Add model** to register any OpenAI-compatible endpoint yourself: name, `model_id`, `base_url`, optional key, and a `vision` checkbox (required for image/video/3D). This is also how you plug in **local models served by vLLM / LMDeploy / SGLang / Ollama** — leave the key blank; see [Local models](README.md#local-models-vllm--lmdeploy--sglang--ollama) in the main README.
4. The new model appears in the `MODEL` dropdown immediately, and is available to the CLI/SDK too.

### Image

![parse image](assets/images/parsing-image.png)

1. Drop an image (or click a sample thumbnail).
2. Pick the **GROUNDING** backend: `vlm` (VLM boxes, no local weights), `sam2` (box-prompted masks), or `sam3` (concept segmentation — best masks; backends without downloaded weights show as "not ready").
3. `Parse →`. Results: every object gets a bounding box + segmentation mask; click a node in the graph (or a mask in the image) to spotlight the pair, and per-pair relations are listed with their evidence.

### Video

![parse video](assets/images/parsing-video.png)

1. Drop a short clip (mp4). Pick the **GROUNDING** backend (`vlm` / `sam2` / `sam3`) — seeds are propagated densely with SAM 2 either way.
2. `Parse →`. Video runs the precise pipeline (keyframes → per-frame parsing → dense track association → temporal aggregation), so expect a few seconds per frame on laptop hardware.
3. The result is a 2×2 layout: **(top-left)** the player with mask/box tracks following playback, **(top-right)** entity & relation timeline lanes, **(bottom-left)** JSON, **(bottom-right)** the graph — nodes and edges **appear and disappear in sync with the playhead**, and every edge carries its time range.

### 3D

![parse 3D](assets/images/parsing-3D.png)

1. Drop a colored point cloud / mesh (`.ply`, `.pcd`) or click a bundled 3RScan sample.
2. Pick the **SEG** backend: `gt` (dataset ground-truth instances, for upper-bound studies), `sam3` (multi-view SAM 3 fusion), or `geometric` (DBSCAN clustering, no weights needed).
3. `Parse →`. The pipeline renders the scene from multiple views, segments instances, names them with the VLM, and derives **3DSSG-style spatial relations** deterministically from geometry.
4. The viewer: **drag** to rotate, **scroll** to zoom, **click** an instance to focus it (others fade to grayscale). Toggles: `solid / points` rendering, `instance / original` colors, `OBB / hide boxes`. The ceiling is stripped automatically so the room interior is visible.

## Evaluation

![evaluation](assets/images/evaluation.png)

1. Open **Evaluation** from the top bar (`/eval.html`).
2. Upload **GOLD** and **PRED** SceneGraph JSON — a single graph or an array aligned by index; the format is exactly the Parse page's "Download JSON" export (text, image, and video graphs are all supported). Click **Load sample data** to see a working pair.
3. Pick protocols (**SGDet / SGCls / PredCls / Phrase**), triplet metrics (Recall@K, No-Graph-Constraint R@K, Mean R@K, Top-K accuracy, with editable K values), and extra metrics (predicate accuracy, node P/R/F1, grounding IoU).
4. Choose the label **MATCH** mode (`closed` / `exact` / `synset` / `soft`) and the IoU threshold used for node correspondence (Hungarian matching).
5. Click `Evaluate →` for per-protocol tables; the same implementation powers `omnisg eval` on the CLI.

## API Docs

![api guidance](assets/images/api.png)

The **API Docs** page (`/api.html`) is the self-contained reference: install, CLI commands, Python SDK, how to choose a model from CLI/SDK, and a table of **every configuration key** in `configs/config.yaml` / `configs/models.yaml` with defaults and tuning guidance.
