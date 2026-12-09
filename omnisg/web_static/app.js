/* OmniSG web app (M1: text). No build step; cytoscape is vendored. */
"use strict";

const $ = (sel) => document.querySelector(sel);

const SAMPLES = [
  "A young girl in a red coat is feeding pigeons near the fountain, while her dog waits patiently beside a wooden bench.",
  "The chef places a steaming bowl of ramen on the counter; a customer photographs it with his phone.",
  "Two children fly a blue kite above the beach as their mother watches from under a striped umbrella.",
];

/* ---- Node identity colors: 8-color categorical palette (adjacent pairs verified
   color-vision-safe, assigned in fixed order). Beyond 8 nodes, hues cycle with
   alternating lightness shifts; the label text next to each node is the identity fallback. ---- */
function catPalette() {
  const css = getComputedStyle(document.documentElement);
  return Array.from({ length: 8 }, (_, i) => css.getPropertyValue(`--cat${i + 1}`).trim());
}
function hexToRgb(hex) {
  const h = hex.replace("#", "");
  return [0, 2, 4].map((i) => parseInt(h.slice(i, i + 2), 16));
}
function rgbToCss([r, g, b]) { return `rgb(${r | 0}, ${g | 0}, ${b | 0})`; }
function lerp(a, b, t) { return a + (b - a) * t; }
function nodeColors(n) {
  const base = catPalette();
  return Array.from({ length: n }, (_, i) => {
    const rgb = hexToRgb(base[i % base.length]);
    const round = Math.floor(i / base.length);
    if (round === 0) return rgbToCss(rgb);
    // Second round lightened, third round darkened, to distinguish from same-hue first round
    const t = round % 2 === 1 ? 0.35 : -0.3;
    return rgbToCss(rgb.map((v) => t > 0 ? lerp(v, 255, t) : lerp(v, 0, -t)));
  });
}

/* ---------------- state ---------------- */
let cy = null;
let graphData = null;
let sourceText = "";
let colorById = {};
let pollTimer = null;
let labelMode = "label"; // "label" = normalized category name | "source" = source-span expression
let selectedFile = null;
let inputMode = "text"; // input modality tab: text | image

const MODE_HINTS = {
  rgbd: "Upload an aligned RGB-D zip with camera.json, intrinsics and metric camera poses — reconstruct and inspect a 3D scene graph",
  text: "Paste any descriptive text — OmniSG extracts entities, relations, and source spans",
  image: "Upload an image — OmniSG detects objects, relations, and localizes each object",
  video: "Upload a video — OmniSG extracts objects, time-varying relations, and time ranges",
  pointcloud: "Upload a colored point cloud (.ply/.pcd/.npy/.npz) — OmniSG segments 3D instances, names them, and infers spatial relations",
};

/* Provenance of the bundled sample cases, shown under the sample chips. */
const SAMPLE_SOURCES = {
  image: "dog-park.jpg: Lorem Picsum (Unsplash licence). Add your own images to examples/images/.",
  video: "No sample videos are bundled; add clips to examples/videos/.",
  pointcloud: "No sample scans are bundled (3RScan terms of use); add 3RScan scans to examples/3D/<scan_id>/.",
};

const MODE_MEDIA = {
  rgbd: { accept: ".zip", drop: "Drop an RGB-D archive here, or ", pick: "choose a .zip file" },
  image: { accept: "image/*", drop: "Drop an image here, or ", pick: "choose an image" },
  video: { accept: "video/*", drop: "Drop a video here, or ", pick: "choose a video" },
  pointcloud: { accept: ".ply,.pcd,.npy,.npz", drop: "Drop a point cloud here, or ", pick: "choose a file" },
};

// Per-modality pipeline choice; 3D defaults to node-first (the main triple-round pipeline).
const pipelineChoice = { image: "node_first", video: "node_first", pointcloud: "node_first", rgbd: "node_first" };
const PIPELINE_MODES = ["image", "video", "pointcloud", "rgbd"];
const is3d = (mode) => ["pointcloud", "rgbd"].includes(mode);

function setInputMode(mode) {
  inputMode = mode;
  if (pipelineChoice[mode]) $("#pipeline-mode").value = pipelineChoice[mode];
  if (selectedFile) setSelectedFile(null); // clear the selected media file on modality switch
  document.querySelectorAll("#mode-tabs button[data-mode]")
    .forEach((b) => b.classList.toggle("on", b.dataset.mode === mode));
  $("#panel-text").classList.toggle("hidden", mode !== "text");
  $("#panel-image").classList.toggle("hidden", mode === "text"); // image/video/3D share the media panel
  updatePipelineControls();
  if (mode === "image" || mode === "video") populateGroundOps(mode);
  const media = MODE_MEDIA[mode] || MODE_MEDIA.image;
  $("#file-input").accept = media.accept;
  $("#dz-hint").childNodes[0].textContent = media.drop;
  $("#pick-file").textContent = media.pick;
  $("#mode-hint").textContent = MODE_HINTS[mode] || "";
  renderSamples(); // text = text samples; other modes = chips for the matching example files
}

function updatePipelineControls() {
  const nodeFirst = $("#pipeline-mode").value === "node_first";
  $("#pipeline-row").classList.toggle("hidden", !PIPELINE_MODES.includes(inputMode));
  $("#ground-op").parentElement.classList.toggle("hidden",
    !["image", "video"].includes(inputMode));
  $("#seg-row").classList.toggle("hidden", !(is3d(inputMode) && !nodeFirst));
  $("#relation-row").classList.toggle("hidden", !nodeFirst || !PIPELINE_MODES.includes(inputMode));
  $("#relation-model").classList.toggle("hidden", $("#relation-backend").value !== "vlm");
  $("#node-first-3d-hint").classList.toggle("hidden", !is3d(inputMode) || !nodeFirst);
  $("#rgbd-tsdf-hint").classList.toggle("hidden", inputMode !== "rgbd" || !nodeFirst);
}

$("#pipeline-mode").addEventListener("change", () => {
  if (pipelineChoice[inputMode]) pipelineChoice[inputMode] = $("#pipeline-mode").value;
  updatePipelineControls();
});
$("#relation-backend").addEventListener("change", updatePipelineControls);

/* ---------------- init ---------------- */
async function loadModels() {
  const models = await (await fetch("api/models")).json();
  const sel = $("#model");
  const relationSel = $("#relation-model");
  const previousRelation = relationSel.value;
  relationSel.innerHTML = '<option value="">Use main model</option>';
  sel.innerHTML = "";
  for (const m of models) {
    const opt = document.createElement("option");
    opt.value = m.name;
    opt.textContent = m.name + (m.default ? " · default" : "");
    if (m.default) opt.selected = true;
    sel.appendChild(opt);
    if (m.capabilities?.includes("vision")) {
      const relationOpt = document.createElement("option");
      relationOpt.value = m.name;
      relationOpt.textContent = m.name;
      relationSel.appendChild(relationOpt);
    }
  }
  if ([...relationSel.options].some((o) => o.value === previousRelation)) relationSel.value = previousRelation;
}

let mediaExamples = { image: [], video: [], pointcloud: [] };

function renderSamples() {
  const box = $("#samples");
  box.innerHTML = "";
  const note = $("#sample-note");
  const hasMedia = inputMode !== "text" && (mediaExamples[inputMode] || []).length > 0;
  note.textContent = hasMedia ? SAMPLE_SOURCES[inputMode] || "" : "";
  note.classList.toggle("hidden", !hasMedia);
  if (inputMode === "text") {
    SAMPLES.forEach((s, i) => {
      const b = document.createElement("button");
      b.className = "chip";
      b.textContent = `Sample ${i + 1}`;
      b.title = s;
      b.onclick = () => { $("#input").value = s; };
      box.appendChild(b);
    });
    return;
  }
  const defaultType = { video: "video/mp4", pointcloud: "application/octet-stream" }[inputMode]
    || "image/jpeg";
  (mediaExamples[inputMode] || []).forEach((ex) => {
    const b = document.createElement("button");
    b.className = "chip" + (inputMode === "image" ? " img-chip" : "");
    b.title = ex.name;
    b.innerHTML = inputMode === "image"
      ? `<img src="${ex.url}" alt="${esc(ex.name)}" loading="lazy">`
      : `${inputMode === "pointcloud" ? "🧊" : "🎬"} ${esc(ex.name)}`;
    b.onclick = async () => {
      if (inputMode === "pointcloud") {
        // 3D examples are referenced by their server-side path (sibling files like
        // textured obj/semseg must stay in the same directory); avoids downloading
        // tens of MB of ply content
        const f = new File([new Blob([])], ex.name, { type: defaultType });
        f._exampleRef = ex.name;
        setSelectedFile(f);
        return;
      }
      const blob = await (await fetch(ex.url)).blob();
      setSelectedFile(new File([blob], ex.name, { type: blob.type || defaultType }));
    };
    box.appendChild(b);
  });
}

let groundOps = null; // per-modality grounding options from /api/operators

function populateGroundOps(mode) {
  const sel = $("#ground-op");
  const list = groundOps?.[mode]?.ground;
  if (!list) return;
  sel.innerHTML = "";
  for (const op of list) {
    const opt = document.createElement("option");
    opt.value = op.name;
    opt.textContent = op.label + (op.default ? " · default" : "");
    if (!op.available) {
      opt.disabled = true;
      opt.textContent += " (not ready)";
      opt.title = op.hint;
    }
    if (op.default && op.available) opt.selected = true;
    sel.appendChild(opt);
  }
}

async function loadOperators() {
  groundOps = await (await fetch("api/operators")).json();
  populateGroundOps(inputMode === "video" ? "video" : "image");
}

async function loadMediaExamples() {
  for (const kind of ["image", "video", "pointcloud"]) {
    try {
      mediaExamples[kind] = await (await fetch(`api/examples?kind=${kind}`)).json();
    } catch { mediaExamples[kind] = []; }
  }
  if (inputMode !== "text") renderSamples();
}

/* ---------------- job flow ---------------- */
async function runParse() {
  const text = $("#input").value.trim();
  if (inputMode !== "text" && !selectedFile) {
    showError({ rgbd: "Select an RGB-D .zip archive first", video: "Select or drop a video first",
                pointcloud: "Select or drop a point cloud file (.ply/.pcd/.npy/.npz) first" }[inputMode]
              || "Select or drop an image first");
    $("#progress").classList.remove("hidden");
    return;
  }
  if (inputMode === "text" && !text) { $("#input").focus(); return; }
  $("#run").disabled = true;
  $("#result").classList.add("hidden");
  $("#detail").classList.add("hidden");
  $("#error").classList.add("hidden");
  $("#progress").classList.remove("hidden");
  $("#steps").innerHTML = "";

  let resp;
  if (inputMode !== "text") {
    const form = new FormData();
    if (selectedFile._exampleRef && inputMode === "pointcloud") {
      form.append("example", selectedFile._exampleRef); // server-side path reference
    } else {
      form.append("file", selectedFile);
    }
    form.append("model", $("#model").value);
    if (PIPELINE_MODES.includes(inputMode)) {
      form.append("pipeline_mode", $("#pipeline-mode").value);
    }
    if (inputMode === "video" || inputMode === "image") {
      form.append("ground", $("#ground-op").value);
    }
    if (PIPELINE_MODES.includes(inputMode) &&
        $("#pipeline-mode").value === "node_first") {
      form.append("relation_backend", $("#relation-backend").value);
      if ($("#relation-backend").value === "vlm" && $("#relation-model").value) {
        form.append("relation_model", $("#relation-model").value);
      }
    }
    if (is3d(inputMode) && $("#pipeline-mode").value !== "node_first") {
      form.append("seg", $("#seg-op").value);
    }
    resp = await fetch("api/jobs/upload", { method: "POST", body: form });
  } else {
    resp = await fetch("api/jobs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, model: $("#model").value }),
    });
  }
  if (!resp.ok) { showError(await resp.text()); return; }
  const { job_id } = await resp.json();
  const pipeline = PIPELINE_MODES.includes(inputMode)
    ? ` · ${$("#pipeline-mode").selectedOptions[0].textContent}` : "";
  $("#job-label").textContent = `job ${job_id}${pipeline}`;
  currentJobId = job_id;
  renderJobControls("running");
  pollTimer = setInterval(() => poll(job_id), 450);
}

/* ---------------- pause / resume / cancel ---------------- */
let currentJobId = null;
const JOB_STATE_TEXT = {
  running: "", pausing: "pausing after the current step…", paused: "paused",
  cancelling: "cancelling after the current step…",
};

function renderJobControls(status) {
  const active = status in JOB_STATE_TEXT;
  $("#job-controls").classList.toggle("hidden", !active);
  if (!active) return;
  $("#job-state").textContent = JOB_STATE_TEXT[status];
  const paused = status === "paused" || status === "pausing";
  $("#job-pause").classList.toggle("hidden", paused);
  $("#job-resume").classList.toggle("hidden", !paused);
  $("#job-pause").disabled = status === "cancelling";
  $("#job-cancel").disabled = status === "cancelling";
}

async function controlJob(action) {
  if (!currentJobId) return;
  if (action === "cancel" && !confirm("Cancel this job?")) return;
  const resp = await fetch(`api/jobs/${currentJobId}/${action}`, { method: "POST" });
  if (resp.ok) renderJobControls((await resp.json()).status);
}

$("#job-pause").addEventListener("click", () => controlJob("pause"));
$("#job-resume").addEventListener("click", () => controlJob("resume"));
$("#job-cancel").addEventListener("click", () => controlJob("cancel"));

async function poll(jobId) {
  const job = await (await fetch(`api/jobs/${jobId}`)).json();
  renderSteps(job.steps || []);
  renderJobControls(job.status);
  if (job.status === "done") {
    clearInterval(pollTimer);
    const res = await (await fetch(`api/jobs/${jobId}/result`)).json();
    $("#run").disabled = false;
    renderResult(res);
  } else if (job.status === "error") {
    clearInterval(pollTimer);
    showError(job.error || "unknown error");
  } else if (job.status === "cancelled") {
    clearInterval(pollTimer);
    $("#run").disabled = false;
    $("#job-label").textContent += " · cancelled";
  }
}

function showError(msg) {
  $("#run").disabled = false;
  const box = $("#error");
  box.textContent = msg;
  box.classList.remove("hidden");
}

function renderSteps(steps) {
  const ol = $("#steps");
  ol.innerHTML = "";
  for (const s of steps) {
    const li = document.createElement("li");
    li.className = `step ${s.status}`;
    li.innerHTML = `<span class="dot"></span><span class="op">${esc(s.id)} · ${esc(s.op)}</span>
      <span class="summary">${esc(s.summary || ({ running: "running…", paused: "paused — waiting to start", cancelled: "cancelled" }[s.status] || ""))}</span>`;
    ol.appendChild(li);
  }
}

/* ---------------- result rendering ---------------- */
function truncate(t, n = 42) { return t.length > n ? t.slice(0, n - 2) + "…" : t; }

function displayName(node) {
  if (labelMode === "source") {
    if (node.raw_label) return truncate(node.raw_label); // image: VLM fine-grained name
    if (node.grounding?.type === "text_span" && node.grounding.spans.length) {
      const sp = node.grounding.spans[0]; // text: first expression in the source
      return truncate(sourceText.slice(sp.start, sp.end));
    }
  }
  return node.label;
}

function displayPredicate(edge) {
  // In raw mode edge predicates switch to natural-language expressions (3D: 3DSSG definition <-> natural language)
  return (labelMode === "source" && edge.raw_predicate) ? edge.raw_predicate
                                                        : edge.predicate;
}

function renderResult(res) {
  const graph = res.graph;
  graphData = graph;
  sourceText = res.text || "";
  const n = graph.nodes.length;
  const colors = nodeColors(n);
  colorById = Object.fromEntries(graph.nodes.map((node, i) => [node.id, colors[i]]));

  $("#stats").textContent =
    `${n} nodes · ${graph.edges.length} edges · model ${graph.meta.model || "?"}`;
  $("#model-used").textContent = `model: ${graph.meta.model || "-"}`;
  $("#result").classList.remove("hidden");

  const modality = res.modality;
  $("#source-label").textContent =
    { image: "SOURCE · image", video: "SOURCE · video",
      rgbd: "SOURCE · RGB-D reconstructed scene", pointcloud: "SOURCE · point cloud" }[modality]
    || "SOURCE · text";
  $("#text-view").classList.toggle("hidden", modality !== "text");
  $("#image-view").classList.toggle("hidden", modality !== "image");
  $("#video-view").classList.toggle("hidden", modality !== "video");
  $("#pc-view").classList.toggle("hidden", !["pointcloud", "rgbd"].includes(modality));
  // Video-specific 2x2 grid: video | lanes / JSON | graph; other modalities keep the original layout
  $("#result").classList.toggle("video-mode", modality === "video");
  $("#video-lanes").classList.toggle("hidden", modality !== "video");
  if (!["pointcloud", "rgbd"].includes(modality)) disposePc();
  if (modality === "image") {
    renderImage(res.input_url, graph);
  } else if (modality === "video") {
    renderVideo(res.input_url, graph);
  } else if (["pointcloud", "rgbd"].includes(modality)) {
    renderPointcloud(res, graph);
  } else {
    renderText(sourceText, graph);
  }
  renderGraph(graph);
  $("#json-view").textContent = JSON.stringify(graph, null, 2);
}

/* ---- 3D: Three.js point cloud viewer (instance coloring / OBB / pick-to-select sync) ---- */
let pcState = null;

function disposePc() {
  if (!pcState) return;
  cancelAnimationFrame(pcState.raf);
  pcState.controls.dispose();
  pcState.renderer.dispose();
  pcState = null;
}

async function renderPointcloud(res, graph) {
  const view = $("#pc-view");
  view.innerHTML = "";
  disposePc();
  if (!res.pc_url) { view.textContent = "No point-cloud artifacts"; return; }
  let bufs;
  try {
    bufs = await Promise.all(["points.bin", "colors.bin", "instances.bin"].map(
      async (n) => {
        const r = await fetch(`${res.pc_url}/${n}`);
        if (!r.ok) throw new Error(n);
        return r.arrayBuffer();
      }));
  } catch (e) { view.textContent = `Failed to load point-cloud artifacts (${e.message})`; return; }
  let facesBuf = null; // has triangle faces -> solid mesh rendering (3RScan annotated PLY is really a mesh)
  try {
    const r = await fetch(`${res.pc_url}/faces.bin`);
    if (r.ok) facesBuf = await r.arrayBuffer();
  } catch { /* no face data -> fall back to point rendering */ }
  const pos = new Float32Array(bufs[0]);
  const colU8 = new Uint8Array(bufs[1]);
  const inst = new Uint16Array(bufs[2]);
  const n = pos.length / 3;

  // Two color buffers: original RGB / instance colors (same colors as the graph, unassigned points dimmed)
  const colOrig = new Float32Array(n * 3);
  for (let i = 0; i < n * 3; i++) colOrig[i] = colU8[i] / 255;
  const rgbOf = {};
  graph.nodes.forEach((node) => { rgbOf[node.id] = cssColorToRgb(colorById[node.id]); });
  const colInst = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    const nid = inst[i] > 0 ? `n${inst[i] - 1}` : null;
    const rgb = (nid && rgbOf[nid]) || [120, 120, 120];
    const k = nid ? 1 : 0.3;
    colInst[i * 3] = (rgb[0] / 255) * k;
    colInst[i * 3 + 1] = (rgb[1] / 255) * k;
    colInst[i * 3 + 2] = (rgb[2] / 255) * k;
  }

  // Scene bounds and camera
  const mn = [1e9, 1e9, 1e9], mx = [-1e9, -1e9, -1e9];
  for (let i = 0; i < n; i++) {
    for (let a = 0; a < 3; a++) {
      const v = pos[i * 3 + a];
      if (v < mn[a]) mn[a] = v;
      if (v > mx[a]) mx[a] = v;
    }
  }
  const center = new THREE.Vector3((mn[0] + mx[0]) / 2, (mn[1] + mx[1]) / 2,
                                   (mn[2] + mx[2]) / 2);
  const extent = Math.hypot(mx[0] - mn[0], mx[1] - mn[1], mx[2] - mn[2]) || 1;

  const hasMesh = !!(facesBuf && facesBuf.byteLength >= 36);
  const bar = document.createElement("div");
  bar.className = "pc-bar";
  bar.innerHTML =
    (hasMesh ? `<div class="seg-toggle" role="group" aria-label="Render mode">
      <button data-pc-render="mesh" class="on">solid</button>
      <button data-pc-render="points">points</button></div>` : "") +
    `<div class="seg-toggle" role="group" aria-label="Point-cloud coloring">
      <button data-pc-color="inst">instance</button>
      <button data-pc-color="orig">original</button></div>
    <div class="seg-toggle" role="group" aria-label="OBB visibility">
      <button data-pc-obb="on" class="on">OBB</button>
      <button data-pc-obb="off">hide boxes</button></div>
    <span class="hint">drag to rotate · scroll to zoom · click an instance</span>`;
  view.appendChild(bar);
  // Fold the point/instance stats into the compact SOURCE header line
  $("#source-label").textContent =
    `SOURCE · point cloud · ${n.toLocaleString()} pts · ${graph.nodes.length} instances`;

  const width = view.clientWidth ? view.clientWidth - 20 : 620;
  const height = 440;
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(window.devicePixelRatio || 1);
  renderer.setSize(width, height);
  view.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(
    getComputedStyle(document.documentElement).getPropertyValue("--paper").trim() || "#f5f5f2");
  const camera = new THREE.PerspectiveCamera(55, width / height,
                                             extent / 500, extent * 30);
  camera.up.set(0, 0, 1); // scene convention is z-up
  // Initial distance computed from the FOV so the whole scene fits in view (not clipped)
  const fitDist = (extent / 2) / Math.tan((55 / 2) * Math.PI / 180) * 1.25;
  const dir = new THREE.Vector3(0.62, -0.62, 0.48).normalize();
  camera.position.copy(center).addScaledVector(dir, fitDist);
  const controls = new THREE.OrbitControls(camera, renderer.domElement);
  controls.target.copy(center);
  controls.enableDamping = true;
  controls.update();

  // Ceiling stripping (same rule as backend strip_ceiling_faces: near-vertical normal
  // + height in the upper part of the room) -- lets both solid and point modes look
  // into the room from above. Walls with horizontal normals are unaffected.
  const posAttr = new THREE.BufferAttribute(pos, 3);
  const colorAttr = new THREE.BufferAttribute(new Float32Array(n * 3), 3);
  let meshIndex = null, pointsIndex = null;
  if (hasMesh) {
    const facesAll = new Uint32Array(facesBuf);
    const zs = [];
    const stride = Math.max(1, Math.floor(n / 5000));
    for (let i = 0; i < n; i += stride) zs.push(pos[i * 3 + 2]);
    zs.sort((a, b) => a - b);
    const zFloor = zs[Math.floor(zs.length * 0.01)];
    const zTop = zs[Math.floor(zs.length * 0.98)];
    const cut = zFloor + 0.6 * Math.max(zTop - zFloor, 0.5);
    const kept = [];
    const keepV = new Uint8Array(n);   // vertices referenced by kept faces
    const refd = new Uint8Array(n);    // vertices referenced by any face
    for (let f = 0; f < facesAll.length; f += 3) {
      const a = facesAll[f], b = facesAll[f + 1], c = facesAll[f + 2];
      refd[a] = refd[b] = refd[c] = 1;
      const ax = pos[a * 3], ay = pos[a * 3 + 1], az = pos[a * 3 + 2];
      const ux = pos[b * 3] - ax, uy = pos[b * 3 + 1] - ay, uz = pos[b * 3 + 2] - az;
      const vx = pos[c * 3] - ax, vy = pos[c * 3 + 1] - ay, vz = pos[c * 3 + 2] - az;
      const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
      const len = Math.hypot(nx, ny, nz) || 1e-9;
      const meanZ = (az + pos[b * 3 + 2] + pos[c * 3 + 2]) / 3;
      if (!(Math.abs(nz) / len > 0.7 && meanZ > cut)) {
        kept.push(a, b, c);
        keepV[a] = keepV[b] = keepV[c] = 1;
      }
    }
    meshIndex = new Uint32Array(kept);
    // Points mode: vertices on kept faces + points not referenced by any face (surface densification points) below the stripping height
    const pk = [];
    for (let i = 0; i < n; i++) {
      if (keepV[i] || (!refd[i] && pos[i * 3 + 2] <= cut)) pk.push(i);
    }
    pointsIndex = new Uint32Array(pk);
  }

  // Solid and points objects share the position/color buffers (coloring/highlighting applies once for both)
  let meshObj = null;
  if (hasMesh) {
    const geomMesh = new THREE.BufferGeometry();
    geomMesh.setAttribute("position", posAttr);
    geomMesh.setAttribute("color", colorAttr);
    geomMesh.setIndex(new THREE.BufferAttribute(meshIndex, 1));
    meshObj = new THREE.Mesh(geomMesh, new THREE.MeshBasicMaterial({
      vertexColors: true, side: THREE.DoubleSide }));
    scene.add(meshObj);
  }
  const geomPts = new THREE.BufferGeometry();
  geomPts.setAttribute("position", posAttr);
  geomPts.setAttribute("color", colorAttr);
  if (pointsIndex) geomPts.setIndex(new THREE.BufferAttribute(pointsIndex, 1));
  const ptsObj = new THREE.Points(geomPts, new THREE.PointsMaterial({
    size: extent * 0.005, vertexColors: true }));
  scene.add(ptsObj);
  if (meshObj) ptsObj.visible = false; // default solid, switchable
  const currentObj = () => (meshObj && meshObj.visible ? meshObj : ptsObj);

  // OBB wireframes (yaw-only, schema rotation=[yaw])
  const boxes = {};
  for (const node of graph.nodes) {
    const b = node.grounding?.bbox3d;
    if (!b) continue;
    const g = new THREE.BoxGeometry(Math.max(b.size[0], 0.01),
                                    Math.max(b.size[1], 0.01),
                                    Math.max(b.size[2], 0.01));
    const rgb = rgbOf[node.id] || [120, 120, 120];
    const line = new THREE.LineSegments(
      new THREE.EdgesGeometry(g),
      new THREE.LineBasicMaterial({
        color: new THREE.Color(rgb[0] / 255, rgb[1] / 255, rgb[2] / 255),
        transparent: true, opacity: 0.5 }));
    line.rotation.z = (b.rotation && b.rotation[0]) || 0;
    line.position.set(b.center[0], b.center[1], b.center[2]);
    scene.add(line);
    boxes[node.id] = line;
  }

  // Click -> hit instance -> graph sync (mesh uses the hit face's vertex, points use the point index)
  const ray = new THREE.Raycaster();
  ray.params.Points = { threshold: extent * 0.008 };
  renderer.domElement.addEventListener("click", (ev) => {
    const r = renderer.domElement.getBoundingClientRect();
    const ndc = new THREE.Vector2(((ev.clientX - r.left) / r.width) * 2 - 1,
                                  -(((ev.clientY - r.top) / r.height) * 2 - 1));
    ray.setFromCamera(ndc, camera);
    const hits = ray.intersectObject(currentObj());
    const idx = hits.length
      ? (hits[0].face ? hits[0].face.a : hits[0].index) : -1;
    if (idx >= 0 && inst[idx] > 0) {
      selectNode(`n${inst[idx] - 1}`);
    } else {
      clearSelection();
    }
  });

  pcState = { renderer, scene, camera, controls, boxes, raf: 0,
              // mesh (real appearance) defaults to original colors; pure points (mostly instance false-color scenes) default to instance colors
              mode: hasMesh ? "orig" : "inst",
              focus: null, inst, colorAttr, colOrig, colInst,
              numNodes: graph.nodes.length };
  bar.querySelectorAll("button[data-pc-render]").forEach((btn) => {
    btn.addEventListener("click", () => {
      bar.querySelectorAll("button[data-pc-render]")
        .forEach((b) => b.classList.toggle("on", b === btn));
      const solid = btn.dataset.pcRender === "mesh";
      if (meshObj) meshObj.visible = solid;
      ptsObj.visible = !solid;
    });
  });
  bar.querySelectorAll("button[data-pc-color]").forEach((btn) => {
    btn.classList.toggle("on", btn.dataset.pcColor === pcState.mode);
    btn.addEventListener("click", () => {
      bar.querySelectorAll("button[data-pc-color]")
        .forEach((b) => b.classList.toggle("on", b === btn));
      pcState.mode = btn.dataset.pcColor;
      repaintPcColors();
    });
  });
  bar.querySelectorAll("button[data-pc-obb]").forEach((btn) => {
    btn.addEventListener("click", () => {
      bar.querySelectorAll("button[data-pc-obb]")
        .forEach((b) => b.classList.toggle("on", b === btn));
      const show = btn.dataset.pcObb === "on";
      Object.values(boxes).forEach((line) => { line.visible = show; });
    });
  });
  repaintPcColors();
  const loop = () => {
    controls.update();
    renderer.render(scene, camera);
    pcState.raf = requestAnimationFrame(loop);
  };
  loop();
}

function repaintPcColors() {
  // No selection: color everything by the current mode; with a selection (paper-style
  // highlight): selected instances keep their instance-color highlight, the rest are
  // pushed to grayscale -- shapes stay recognizable but attention is focused
  if (!pcState) return;
  const { colorAttr, colOrig, colInst, inst, focus } = pcState;
  const arr = colorAttr.array;
  const src = pcState.mode === "orig" ? colOrig : colInst;
  if (!focus || !focus.length) {
    arr.set(src);
  } else {
    const member = new Uint8Array(pcState.numNodes + 1);
    for (const id of focus) member[parseInt(id.slice(1), 10) + 1] = 1;
    const nPts = inst.length;
    for (let i = 0; i < nPts; i++) {
      const j = i * 3;
      if (member[inst[i]]) {
        arr[j] = colInst[j]; arr[j + 1] = colInst[j + 1]; arr[j + 2] = colInst[j + 2];
      } else {
        const g = (colOrig[j] + colOrig[j + 1] + colOrig[j + 2]) / 3 * 0.45 + 0.12;
        arr[j] = g; arr[j + 1] = g; arr[j + 2] = g;
      }
    }
  }
  colorAttr.needsUpdate = true;
}

function pcSetFocus(ids) {
  // ids = null restores everything; otherwise focus these nodes: point-cloud highlight + OBB emphasis
  if (!pcState) return;
  pcState.focus = ids;
  for (const [nid, line] of Object.entries(pcState.boxes)) {
    line.material.opacity = !ids ? 0.5 : (ids.includes(nid) ? 1.0 : 0.06);
  }
  repaintPcColors();
}

function pcSetHot(nodeId, on) {
  if (!pcState) return;
  const line = pcState.boxes[nodeId];
  if (!line) return;
  const focused = pcState.focus;
  line.material.opacity = on ? 1.0
    : (!focused ? 0.5 : (focused.includes(nodeId) ? 1.0 : 0.06));
}

/* ---- Video: player + dense track per-frame overlay + entity/relation timeline lanes ---- */
// nodeId -> {boxTrack, maskTrack, boxTol, maskTol, el, W, H};
// sparse tracks (no SAM2 propagation) have large time gaps -> tolerance window automatically degrades to a +/-1.2s anchor-frame window
let videoTracks = {};

function medianGap(regions) {
  if (regions.length < 2) return null;
  const gaps = regions.slice(1).map((r, i) => r.time - regions[i].time)
    .filter((g) => g > 0).sort((a, b) => a - b);
  return gaps[Math.floor(gaps.length / 2)] || null;
}

function toleranceOf(regions) {
  const med = medianGap(regions);
  return med === null ? 1.2 : Math.max(0.12, Math.min(1.2, med * 1.6));
}

function nearestRegion(regions, t, tol) {
  if (!regions.length) return null;
  let lo = 0, hi = regions.length - 1; // binary search over time-ascending order
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (regions[mid].time < t) lo = mid + 1; else hi = mid;
  }
  let best = regions[lo];
  if (lo > 0 && Math.abs(regions[lo - 1].time - t) < Math.abs(best.time - t)) {
    best = regions[lo - 1];
  }
  return Math.abs(best.time - t) <= tol ? best : null;
}

function renderVideo(inputUrl, graph) {
  const view = $("#video-view");
  view.innerHTML = "";
  const wrap = document.createElement("div");
  wrap.className = "img-wrap";
  const vid = document.createElement("video");
  vid.src = inputUrl;
  vid.controls = true;
  wrap.appendChild(vid);
  view.appendChild(wrap);
  // Lanes go in their own cell on the right (grid cell (1,2)), synced with playback
  const lanesBody = document.querySelector("#video-lanes .lanes-body");
  lanesBody.innerHTML = "";
  const tl = document.createElement("div");
  tl.className = "timeline";
  lanesBody.appendChild(tl);

  vid.addEventListener("loadedmetadata", () => {
    const W = vid.videoWidth, H = vid.videoHeight;
    const dur = vid.duration || 1;
    videoTracks = {};
    buildVideoMaskLayers(graph, W, H, wrap);
    for (const node of graph.nodes) {
      const g = node.grounding;
      if (g?.type !== "video_track" || !g.track?.length) continue;
      const fallbackT = g.time_range?.[0] ?? 0;
      const boxTrack = g.track.filter((r) => r.bbox)
        .map((r) => ({ ...r, time: r.time ?? fallbackT }));
      if (!boxTrack.length) continue;
      const el = document.createElement("div");
      el.className = boxTrack.some((r) => r.mask_rle) ? "bbox has-mask" : "bbox";
      el.dataset.node = node.id;
      el.style.setProperty("--c", colorById[node.id]);
      el.innerHTML = `<span class="btag">${esc(displayName(node))}</span>`;
      el.addEventListener("mouseenter", () => setHot(node.id, true));
      el.addEventListener("mouseleave", () => setHot(node.id, false));
      el.addEventListener("click", (ev) => { ev.stopPropagation(); selectNode(node.id); });
      wrap.appendChild(el);
      videoTracks[node.id] = { boxTrack, boxTol: toleranceOf(boxTrack), el, W, H };
    }
    buildTimeline(tl, graph, dur, vid);
    // timeupdate is only ~4Hz (enough while paused/seeking); during playback use rAF so dense tracks follow frame by frame
    vid.addEventListener("timeupdate", () => updateVideoTime(vid, graph));
    let rafId = null;
    const rafStep = () => {
      updateVideoTime(vid, graph);
      if (!vid.paused && !vid.ended) rafId = requestAnimationFrame(rafStep);
    };
    vid.addEventListener("play", () => {
      cancelAnimationFrame(rafId);
      rafId = requestAnimationFrame(rafStep);
    });
    updateVideoTime(vid, graph);
  });
}

function buildTimeline(container, graph, dur, vid) {
  container.innerHTML = "";
  const nameOf = (id) => {
    const n = graph.nodes.find((n) => n.id === id);
    return n ? displayName(n) : id;
  };
  const addHead = (label) => {
    const head = document.createElement("div");
    head.className = "tl-head";
    head.innerHTML = `<span class="pane-label" style="border:none;padding:0">${label}</span>`;
    container.appendChild(head);
  };
  // (1) Entity lanes: presence intervals derived from tracks (span_recalibrate)
  const tracked = graph.nodes.filter((n) => n.grounding?.type === "video_track" && n.grounding.time_range);
  if (tracked.length) {
    addHead("TIMELINE · entity presence");
    for (const n of tracked) {
      const tr = n.grounding.time_range;
      const left = Math.min(99, (tr[0] / dur) * 100);
      const width = Math.max(1.5, ((tr[1] - tr[0]) / dur) * 100);
      const row = document.createElement("div");
      row.className = "tl-row";
      row.dataset.node = n.id;
      row.title = `${tr[0].toFixed(1)}s – ${tr[1].toFixed(1)}s`;
      row.innerHTML =
        `<span class="tl-label">${esc(displayName(n))}</span>` +
        `<span class="tl-track"><span class="tl-bar" style="left:${left}%;width:${width}%;--c:${colorById[n.id]}"></span>` +
        `<span class="tl-cursor"></span></span>`;
      row.addEventListener("click", () => { vid.currentTime = tr[0] + 0.01; selectNode(n.id); });
      row.addEventListener("mouseenter", () => setHot(n.id, true));
      row.addEventListener("mouseleave", () => setHot(n.id, false));
      container.appendChild(row);
    }
  }
  // (2) Relation lanes
  addHead("TIMELINE · relation time ranges");
  for (const e of graph.edges) {
    const tr = e.time_range || [0, dur];
    const left = Math.min(99, (tr[0] / dur) * 100);
    const width = Math.max(1.5, ((tr[1] - tr[0]) / dur) * 100);
    const row = document.createElement("div");
    row.className = "tl-row";
    row.dataset.edge = e.id;
    row.title = `${tr[0].toFixed(1)}s – ${tr[1].toFixed(1)}s`;
    row.innerHTML =
      `<span class="tl-label">${esc(nameOf(e.subject))} —${esc(e.predicate)}→ ${esc(nameOf(e.object))}</span>` +
      `<span class="tl-track"><span class="tl-bar" style="left:${left}%;width:${width}%;--c:${colorById[e.subject]}"></span>` +
      `<span class="tl-cursor"></span></span>`;
    row.addEventListener("click", () => { vid.currentTime = tr[0]; selectEdge(e.id); });
    row.addEventListener("mouseenter", () => setEdgeHot(e.id, true));
    row.addEventListener("mouseleave", () => setEdgeHot(e.id, false));
    container.appendChild(row);
  }
}

function updateVideoTime(vid, graph) {
  const t = vid.currentTime;
  const dur = vid.duration || 1;
  document.querySelectorAll(".tl-cursor").forEach((c) => {
    c.style.left = `${(t / dur) * 100}%`;
  });
  for (const e of graph.edges) {
    const tr = e.time_range;
    const active = tr ? t >= tr[0] && t <= tr[1] : true;
    document.querySelector(`.tl-row[data-edge="${e.id}"]`)?.classList.toggle("tl-active", active);
    if (cy) cy.$(`#${e.id}`).toggleClass("time-inactive", !active);
  }
  // Entity presence: lane highlight + graph node fading
  for (const n of graph.nodes) {
    const tr = n.grounding?.type === "video_track" ? n.grounding.time_range : null;
    const visible = tr ? t >= tr[0] && t <= tr[1] : true;
    document.querySelector(`.tl-row[data-node="${n.id}"]`)?.classList.toggle("tl-active", visible);
    if (cy) cy.$(`#${n.id}`).toggleClass("time-inactive", !visible);
  }
  // bbox per-frame following: take the track region nearest the current time (within the tolerance window)
  for (const [nodeId, st] of Object.entries(videoTracks)) {
    const reg = nearestRegion(st.boxTrack, t, st.boxTol);
    if (!reg) { st.el.style.display = "none"; continue; }
    st.el.style.display = "";
    st.el.style.left = `${(reg.bbox[0] / st.W) * 100}%`;
    st.el.style.top = `${(reg.bbox[1] / st.H) * 100}%`;
    st.el.style.width = `${(reg.bbox[2] / st.W) * 100}%`;
    st.el.style.height = `${(reg.bbox[3] / st.H) * 100}%`;
  }
  // mask per-frame switching (LRU cache for decoded results)
  let changed = false;
  for (const layer of maskLayers) {
    if (!layer.maskTrack) continue; // static layer from image mode
    const reg = nearestRegion(layer.maskTrack, t, layer.maskTol);
    const key = reg ? reg.frame : null;
    if (key === layer.currentKey) continue;
    layer.currentKey = key;
    layer.canvas = reg ? videoMaskCanvas(layer, reg) : null;
    changed = true;
  }
  if (changed) repaintMasks();
}

function videoMaskCanvas(layer, reg) {
  let cv = layer.cache.get(reg.frame);
  if (cv) { // LRU: move to the end on re-access
    layer.cache.delete(reg.frame);
    layer.cache.set(reg.frame, cv);
    return cv;
  }
  cv = rleToCanvas(reg.mask_rle, layer.color, layer.W, layer.H);
  layer.cache.set(reg.frame, cv);
  if (layer.cache.size > 90) {
    layer.cache.delete(layer.cache.keys().next().value);
  }
  return cv;
}

function buildVideoMaskLayers(graph, W, H, wrap) {
  maskLayers = []; maskCtx = null; maskHot = null; maskSolo = null;
  const withMask = graph.nodes.filter((n) =>
    n.grounding?.type === "video_track" && n.grounding.track?.some((r) => r.mask_rle));
  if (!withMask.length) return;
  const overlay = document.createElement("canvas");
  overlay.className = "mask-canvas";
  overlay.width = W; overlay.height = H;
  wrap.appendChild(overlay);
  maskCtx = overlay.getContext("2d");
  for (const node of withMask) {
    const fallbackT = node.grounding.time_range?.[0] ?? 0;
    const maskTrack = node.grounding.track.filter((r) => r.mask_rle)
      .map((r) => ({ ...r, time: r.time ?? fallbackT }));
    maskLayers.push({
      id: node.id, color: cssColorToRgb(colorById[node.id]), W, H,
      maskTrack, maskTol: toleranceOf(maskTrack),
      cache: new Map(), currentKey: undefined, canvas: null, shown: true,
    });
  }
}

/* ---- mask rendering (M2 Stage B: RLE masks produced by sam3_cascade) ---- */
let maskCtx = null, maskLayers = [], maskHot = null, maskSolo = null;

function decodeRle(rleStr) {
  // Mirrors omnisg/vision/rle.py: "{h}x{w}:{counts}", COCO compressed RLE, column-major
  const [header, s] = [rleStr.slice(0, rleStr.indexOf(":")), rleStr.slice(rleStr.indexOf(":") + 1)];
  const [h, w] = header.split("x").map(Number);
  const counts = [];
  let p = 0;
  while (p < s.length) {
    let x = 0, k = 0, c;
    do {
      c = s.charCodeAt(p++) - 48;
      x |= (c & 0x1f) << (5 * k);
      k++;
    } while (c & 0x20);
    if (c & 0x10) x |= -1 << (5 * k);
    if (counts.length > 2) x += counts[counts.length - 2];
    counts.push(x);
  }
  const data = new Uint8Array(h * w); // column-major
  let pos = 0, val = 0;
  for (const cnt of counts) {
    if (val) data.fill(1, pos, pos + cnt);
    pos += cnt;
    val = 1 - val;
  }
  return { h, w, data };
}

function cssColorToRgb(str) {
  const m = str.match(/rgb\((\d+),\s*(\d+),\s*(\d+)\)/);
  if (m) return [+m[1], +m[2], +m[3]];
  return hexToRgb(str.trim());
}

function maskRleOf(node) {
  const g = node.grounding;
  if (!g) return null;
  return g.mask_rle || (g.type === "video_track" ? g.track?.[0]?.mask_rle : null);
}

function rleToCanvas(rleStr, rgb, W, H) {
  const { h, w, data } = decodeRle(rleStr);
  const [r, g, b] = rgb;
  const off = document.createElement("canvas");
  off.width = W; off.height = H;
  const octx = off.getContext("2d");
  const imgData = octx.createImageData(w, h);
  for (let x = 0; x < w; x++) {
    for (let y = 0; y < h; y++) {
      if (data[x * h + y]) {
        const idx = (y * w + x) * 4;
        imgData.data[idx] = r; imgData.data[idx + 1] = g;
        imgData.data[idx + 2] = b; imgData.data[idx + 3] = 255;
      }
    }
  }
  octx.putImageData(imgData, 0, 0);
  return off;
}

function buildMaskLayers(graph, W, H, wrap) {
  maskLayers = []; maskCtx = null; maskHot = null; maskSolo = null;
  const withMask = graph.nodes.filter((n) => maskRleOf(n));
  if (!withMask.length) return;
  const overlay = document.createElement("canvas");
  overlay.className = "mask-canvas";
  overlay.width = W; overlay.height = H;
  wrap.appendChild(overlay);
  maskCtx = overlay.getContext("2d");
  for (const node of withMask) {
    maskLayers.push({
      id: node.id, shown: true,
      canvas: rleToCanvas(maskRleOf(node), cssColorToRgb(colorById[node.id]), W, H),
    });
  }
  repaintMasks();
}

function repaintMasks() {
  if (!maskCtx) return;
  const cv = maskCtx.canvas;
  maskCtx.clearRect(0, 0, cv.width, cv.height);
  for (const layer of maskLayers) {
    if (layer.shown === false || !layer.canvas) continue; // video: skip when no mask at the current time
    let alpha = 0.32;
    if (maskSolo && !maskSolo.includes(layer.id)) alpha = 0.05;
    if (maskHot === layer.id) alpha = 0.55;
    maskCtx.globalAlpha = alpha;
    maskCtx.drawImage(layer.canvas, 0, 0);
  }
  maskCtx.globalAlpha = 1;
}

function renderImage(inputUrl, graph) {
  const view = $("#image-view");
  view.innerHTML = "";
  const wrap = document.createElement("div");
  wrap.className = "img-wrap";
  const img = document.createElement("img");
  img.src = inputUrl;
  img.alt = "input image";
  wrap.appendChild(img);
  view.appendChild(wrap);

  img.onload = () => {
    const W = img.naturalWidth, H = img.naturalHeight;
    buildMaskLayers(graph, W, H, wrap);
    for (const node of graph.nodes) {
      const bbox = node.grounding?.bbox;
      if (node.grounding?.type !== "image_region" || !bbox) continue;
      const [x, y, w, h] = bbox;
      const el = document.createElement("div");
      // With a mask the bbox is outline-only (coloring is handled by the mask layer, the rest of the box stays uncolored)
      el.className = node.grounding?.mask_rle ? "bbox has-mask" : "bbox";
      el.dataset.node = node.id;
      el.style.setProperty("--c", colorById[node.id]);
      el.style.left = `${(x / W) * 100}%`;
      el.style.top = `${(y / H) * 100}%`;
      el.style.width = `${(w / W) * 100}%`;
      el.style.height = `${(h / H) * 100}%`;
      el.innerHTML = `<span class="btag">${esc(displayName(node))}</span>`;
      el.addEventListener("mouseenter", () => setHot(node.id, true));
      el.addEventListener("mouseleave", () => setHot(node.id, false));
      el.addEventListener("click", (ev) => { ev.stopPropagation(); selectNode(node.id); });
      wrap.appendChild(el);
    }
  };
}

function esc(s) {
  return String(s).replace(/[&<>"']/g, (c) =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function renderText(text, graph) {
  /* Two annotation layers: nodes = colored highlights; relation evidence = dashed underline.
     The layers may overlap arbitrarily, so the text is cut into segments at every boundary
     and styles are composed per segment. */
  const nodeMarks = [];
  for (const node of graph.nodes) {
    if (node.grounding?.type === "text_span") {
      for (const sp of node.grounding.spans) nodeMarks.push({ ...sp, id: node.id });
    }
  }
  const relMarks = [];
  for (const edge of graph.edges) {
    const ev = edge.evidence?.text_span;
    if (ev) relMarks.push({ start: ev.start, end: ev.end, id: edge.id });
  }
  const cuts = new Set([0, text.length]);
  for (const m of [...nodeMarks, ...relMarks]) { cuts.add(m.start); cuts.add(m.end); }
  const bounds = [...cuts].sort((a, b) => a - b);

  let html = "";
  for (let i = 0; i < bounds.length - 1; i++) {
    const [s, e] = [bounds[i], bounds[i + 1]];
    if (s >= e) continue;
    const nodeM = nodeMarks.find((m) => m.start <= s && e <= m.end);
    const edgeIds = relMarks.filter((m) => m.start <= s && e <= m.end).map((m) => m.id);
    const seg = esc(text.slice(s, e));
    if (!nodeM && !edgeIds.length) { html += seg; continue; }
    const cls = ["seg", nodeM ? "hl" : "", edgeIds.length ? "rel" : ""].join(" ").trim();
    const attrs = [
      nodeM ? `data-node="${nodeM.id}" style="--c:${colorById[nodeM.id]}"` : "",
      edgeIds.length ? `data-edges="${edgeIds.join(" ")}"` : "",
    ].join(" ");
    html += `<span class="${cls}" ${attrs}>${seg}</span>`;
  }
  const view = $("#text-view");
  view.innerHTML = html;

  view.querySelectorAll(".seg").forEach((el) => {
    const nodeId = el.dataset.node;
    const edgeIds = (el.dataset.edges || "").split(" ").filter(Boolean);
    el.addEventListener("mouseenter", () => {
      if (nodeId) setHot(nodeId, true);
      edgeIds.forEach((id) => setEdgeHot(id, true));
    });
    el.addEventListener("mouseleave", () => {
      if (nodeId) setHot(nodeId, false);
      edgeIds.forEach((id) => setEdgeHot(id, false));
    });
    el.addEventListener("click", () => {
      if (nodeId) selectNode(nodeId);
      else if (edgeIds.length) selectEdge(edgeIds[0]);
    });
  });
}

function renderGraph(graph) {
  const inkColor = getComputedStyle(document.documentElement).getPropertyValue("--ink").trim();
  const lineColor = getComputedStyle(document.documentElement).getPropertyValue("--muted").trim();
  const elements = [
    ...graph.nodes.map((n) => ({
      data: { id: n.id, label: displayName(n), color: colorById[n.id] },
      classes: n.grounding ? "" : "ungrounded",
    })),
    ...graph.edges.map((e) => ({
      data: { id: e.id, source: e.subject, target: e.object,
              label: displayPredicate(e) },
    })),
  ];
  if (cy) cy.destroy();
  cy = cytoscape({
    container: $("#cy"),
    elements,
    style: [
      { selector: "node", style: {
        "background-color": "data(color)",
        "label": "data(label)",
        "color": inkColor,
        "font-family": "SF Mono, Menlo, monospace",
        "font-size": 10,
        "text-valign": "bottom",
        "text-margin-y": 5,
        "text-wrap": "wrap", "text-max-width": 110,
        "width": 20, "height": 20,
        "border-width": 2, "border-color": "data(color)",
      }},
      { selector: "node.ungrounded", style: { "background-opacity": 0.35, "border-style": "dashed" } },
      { selector: "edge", style: {
        "curve-style": "bezier",
        "width": 1.5,
        "line-color": lineColor, "line-opacity": 0.55,
        "target-arrow-shape": "triangle", "target-arrow-color": lineColor, "arrow-scale": 0.8,
        "label": "data(label)",
        "font-family": "SF Mono, Menlo, monospace", "font-size": 9,
        "color": lineColor,
        "text-background-color": getComputedStyle(document.documentElement).getPropertyValue("--card").trim(),
        "text-background-opacity": 0.9, "text-background-padding": 2,
        "text-rotation": "autorotate",
      }},
      { selector: "node.hot", style: { "border-width": 4, "width": 24, "height": 24 } },
      { selector: "edge.hot", style: {
        "line-color": inkColor, "line-opacity": 1, "width": 2.5,
        "target-arrow-color": inkColor, "color": inkColor, "font-weight": "bold",
      }},
      // Video: the graph changes dynamically with playback -- entities absent / relations
      // not holding at the current time are hidden outright
      // (cytoscape automatically hides a node's incident edges when it is hidden)
      { selector: "edge.time-inactive", style: { "display": "none" } },
      { selector: "node.time-inactive", style: { "display": "none" } },
      { selector: ".dimmed", style: { "opacity": 0.25 } },
    ],
    layout: layoutOpts(),
    wheelSensitivity: 0.2,
    // Gesture/button zoom range widened to 0.15-3; excessive initial fit zoom is clamped at layoutstop
    minZoom: 0.15,
    maxZoom: 3,
  });
  cy.on("layoutstop", () => {
    if (cy.zoom() > 1.15) { cy.zoom(1.15); cy.center(); }
  });

  cy.on("mouseover", "node", (ev) => setHot(ev.target.id(), true));
  cy.on("mouseout", "node", (ev) => setHot(ev.target.id(), false));
  cy.on("tap", "node", (ev) => selectNode(ev.target.id()));
  cy.on("mouseover", "edge", (ev) => setEdgeHot(ev.target.id(), true));
  cy.on("mouseout", "edge", (ev) => setEdgeHot(ev.target.id(), false));
  cy.on("tap", "edge", (ev) => selectEdge(ev.target.id()));
  cy.on("tap", (ev) => { if (ev.target === cy) clearSelection(); });
}

function layoutOpts() {
  // Repulsion adapts to node count: small graphs (text, 4-6 nodes) stay compact,
  // large graphs (3D scenes, 20+ nodes) spread out enough to avoid clumping
  const n = graphData?.nodes?.length || 6;
  return { name: "cose", padding: 30, animate: true, animationDuration: 450,
           nodeRepulsion: Math.max(9000, n * n * 900),
           idealEdgeLength: n > 12 ? 130 : 90,
           nodeOverlap: 14, gravity: n > 12 ? 0.35 : 1,
           componentSpacing: 90 };
}

/* ---------------- interaction sync ---------------- */
function setHot(nodeId, on) {
  document.querySelectorAll(`[data-node="${nodeId}"]`)
    .forEach((el) => el.classList.toggle("hot", on));
  if (cy) cy.$(`#${nodeId}`).toggleClass("hot", on);
  maskHot = on ? nodeId : null;
  repaintMasks();
  pcSetHot(nodeId, on);
}

function setEdgeHot(edgeId, on) {
  document.querySelectorAll(".seg.rel").forEach((el) => {
    if ((el.dataset.edges || "").split(" ").includes(edgeId))
      el.classList.toggle("hot-rel", on);
  });
  if (cy) cy.$(`#${edgeId}`).toggleClass("hot", on);
}

function selectEdge(edgeId) {
  const edge = graphData.edges.find((e) => e.id === edgeId);
  if (!edge) return;
  const subj = graphData.nodes.find((n) => n.id === edge.subject);
  const obj = graphData.nodes.find((n) => n.id === edge.object);
  // Text/image: keep only this relation's evidence and its endpoint nodes, dim the rest
  document.querySelectorAll(".seg, .bbox").forEach((el) => {
    const inEdge = (el.dataset.edges || "").split(" ").includes(edgeId);
    const isEnd = el.dataset.node === edge.subject || el.dataset.node === edge.object;
    el.classList.toggle("dim", !(inEdge || isEnd));
    el.classList.toggle("hot-rel", inEdge);
  });
  maskSolo = [edge.subject, edge.object];
  repaintMasks();
  pcSetFocus([edge.subject, edge.object]);
  // Graph: keep only this edge and its endpoints
  cy.elements().addClass("dimmed");
  const cyEdge = cy.$(`#${edgeId}`);
  cyEdge.removeClass("dimmed").addClass("hot");
  cyEdge.connectedNodes().removeClass("dimmed");
  cy.animate({ center: { eles: cyEdge }, duration: 250 });

  const ev = edge.evidence?.text_span;
  const detail = $("#detail");
  detail.innerHTML =
    `<span class="swatch" style="background:${colorById[edge.subject]}"></span>` +
    `<span class="dlabel">${esc(subj?.label || edge.subject)}</span>` +
    `<span class="pred mono">—${esc(edge.predicate)}→</span>` +
    `<span class="swatch" style="background:${colorById[edge.object]}"></span>` +
    `<span class="dlabel">${esc(obj?.label || edge.object)}</span>` +
    `<span class="dmeta">${esc(edgeId)} · conf ${edge.confidence.toFixed(2)}</span>` +
    (!ev && graphData.meta.modality === "text" ? `<span class="warn">no supporting source span</span>` : "") +
    `<span class="flex-gap"></span><button class="ghost" onclick="clearSelection()">Clear</button>`;
  detail.classList.remove("hidden");
}
window.selectEdge = selectEdge;

function selectNode(nodeId) {
  const node = graphData.nodes.find((n) => n.id === nodeId);
  if (!node) return;
  document.querySelectorAll(".seg, .bbox").forEach((el) =>
    el.classList.toggle("dim", el.dataset.node !== nodeId));
  maskSolo = [nodeId];
  repaintMasks();
  pcSetFocus([nodeId]);
  cy.elements().addClass("dimmed");
  const target = cy.$(`#${nodeId}`);
  target.closedNeighborhood().removeClass("dimmed");
  cy.animate({ center: { eles: target }, duration: 250 });

  const spans = node.grounding?.spans?.length || 0;
  const detail = $("#detail");
  detail.innerHTML =
    `<span class="swatch" style="background:${colorById[nodeId]}"></span>` +
    `<span class="dlabel">${esc(node.label)}</span>` +
    (node.raw_label ? `<span class="dmeta">raw: ${esc(node.raw_label)}</span>` : "") +
    node.attributes.map((a) => `<span class="attr">${esc(a)}</span>`).join("") +
    `<span class="dmeta">${esc(nodeId)} · ${spans} span${spans === 1 ? "" : "s"} · conf ${node.confidence.toFixed(2)}</span>` +
    (node.grounding ? "" : `<span class="warn">not grounded in source</span>`) +
    `<span class="flex-gap"></span><button class="ghost" onclick="clearSelection()">Clear</button>`;
  detail.classList.remove("hidden");
}

function clearSelection() {
  document.querySelectorAll(".seg, .bbox").forEach((el) => el.classList.remove("dim", "hot-rel"));
  if (cy) cy.elements().removeClass("dimmed hot");
  $("#detail").classList.add("hidden");
  maskSolo = null; maskHot = null;
  repaintMasks();
  pcSetFocus(null);
}

/* ---------------- file selection ---------------- */
function setSelectedFile(file) {
  if (file) {
    // Point clouds have no standard MIME type, validate by extension; image/video by MIME
    const isPc = /\.(ply|pcd|npy|npz)$/i.test(file.name || "");
    const ok = inputMode === "rgbd" ? /\.zip$/i.test(file.name || "") : inputMode === "pointcloud" ? isPc
      : file.type.startsWith(inputMode === "video" ? "video/" : "image/");
    if (!ok) {
      showError({ rgbd: "RGB-D expects a .zip containing camera.json and aligned color/depth files", video: "Video mode expects a video/* file",
                  pointcloud: "3D mode expects a .ply / .pcd / .npy / .npz point cloud" }[inputMode]
                || "Image mode expects an image/* file");
      return;
    }
  }
  selectedFile = file;
  const chip = $("#file-chip");
  const hint = $("#dz-hint");
  if (file) {
    const url = URL.createObjectURL(file);
    const preview = file.type.startsWith("video/")
      ? `<video src="${url}" muted preload="metadata" style="max-height:7.5rem;max-width:100%;border-radius:6px"></video>`
      : (["pointcloud", "rgbd"].includes(inputMode)
         ? `<span style="font-size:2rem">🧊</span>`
         : `<img src="${url}" alt="">`);
    chip.innerHTML = preview +
      `<span>${esc(file.name)}</span><button title="Remove" id="file-clear">✕</button>`;
    chip.classList.remove("hidden");
    hint.classList.add("hidden");
    chip.querySelector("#file-clear").onclick = () => setSelectedFile(null);
  } else {
    chip.classList.add("hidden");
    chip.innerHTML = "";
    hint.classList.remove("hidden");
    $("#file-input").value = "";
  }
}

$("#mode-tabs").addEventListener("click", (ev) => {
  const btn = ev.target.closest("button[data-mode]");
  if (btn && !btn.disabled) setInputMode(btn.dataset.mode);
});
$("#pick-file").addEventListener("click", () => $("#file-input").click());
$("#file-input").addEventListener("change", (ev) => setSelectedFile(ev.target.files[0] || null));
const dz = $("#dropzone");
["dragenter", "dragover"].forEach((t) => dz.addEventListener(t, (ev) => {
  ev.preventDefault(); dz.classList.add("dragover");
}));
["dragleave", "drop"].forEach((t) => dz.addEventListener(t, (ev) => {
  ev.preventDefault(); dz.classList.remove("dragover");
}));
dz.addEventListener("drop", (ev) => {
  const file = ev.dataTransfer?.files?.[0];
  if (file) setSelectedFile(file);
});
window.clearSelection = clearSelection;

/* ---------------- settings modal ---------------- */
async function openSettings() {
  $("#settings").classList.remove("hidden");
  const list = $("#settings-list");
  list.innerHTML = `<div class="hint">Loading…</div>`;
  const rows = await (await fetch("api/settings/models")).json();
  list.innerHTML = "";
  rows.forEach((m) => list.appendChild(settingsRow(m)));
  list.appendChild(addModelRow());
}

function addModelRow() {
  // Any OpenAI-compatible endpoint can be registered as a new model (GPT / Qwen /
  // InternVL / vLLM / LMDeploy / proxy...), saved into configs/models.local.yaml
  const row = document.createElement("div");
  row.className = "mrow";
  row.innerHTML = `
    <div class="mrow-head">
      <span class="mrow-name">＋ Add model</span>
      <span class="mrow-meta">any OpenAI-compatible endpoint (GPT / Qwen / InternVL / vLLM / proxy…)</span>
    </div>
    <div class="mrow-form">
      <input type="text" class="in-name" placeholder="name (shown in dropdown)" style="max-width:11rem">
      <input type="text" class="in-mid" placeholder="model_id sent on the wire, e.g. internvl3-8b">
      <input type="text" class="in-url" placeholder="base_url, e.g. https://host/v1">
      <input type="password" class="in-key" placeholder="API key (optional)" autocomplete="off">
      <label class="hint" style="display:flex;align-items:center;gap:.3rem;white-space:nowrap">
        <input type="checkbox" class="in-vision" checked> vision</label>
      <button class="ghost b-add">Add</button>
    </div>
    <div class="mrow-result hidden"></div>`;
  const result = row.querySelector(".mrow-result");
  const show = (ok, msg) => {
    result.textContent = (ok ? "✓ " : "✗ ") + msg;
    result.className = `mrow-result ${ok ? "ok" : "fail"}`;
  };
  row.querySelector(".b-add").onclick = async () => {
    const body = {
      name: row.querySelector(".in-name").value.trim(),
      model_id: row.querySelector(".in-mid").value.trim(),
      base_url: row.querySelector(".in-url").value.trim(),
      api_key: row.querySelector(".in-key").value.trim() || null,
      vision: row.querySelector(".in-vision").checked,
    };
    if (!body.name || !body.model_id || !body.base_url) {
      show(false, "name, model_id and base_url are required");
      return;
    }
    const resp = await fetch("api/settings/add", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!resp.ok) { show(false, await resp.text()); return; }
    show(true, `${body.name} added`);
    await loadModels();   // immediately selectable in the top-bar MODEL dropdown
    openSettings();       // re-render the list (new model appears, connectivity can be tested)
  };
  return row;
}

function settingsRow(m) {
  const row = document.createElement("div");
  row.className = "mrow";
  const keyState = !m.key_required
    ? `<span class="key-state on">no key needed</span>`
    : m.key_set
      ? `<span class="key-state on">configured ${esc(m.key_preview)}</span>`
      : `<span class="key-state off">no key set${m.key_env ? " · " + esc(m.key_env) : ""}</span>`;
  row.innerHTML = `
    <div class="mrow-head">
      <span class="mrow-name">${esc(m.name)}</span>
      <span class="mrow-meta">${esc(m.provider)} · ${esc(m.model_id || "")}</span>
      ${keyState}
      ${m.custom ? `<span class="flex-gap"></span>
        <button class="ghost mini b-del" title="Remove this custom model">Delete</button>` : ""}
    </div>
    ${m.provider === "mock" ? "" : `
    <div class="mrow-form">
      <input type="password" class="in-key" placeholder="API key (leave blank to keep current)" autocomplete="off">
      <input type="text" class="in-url" placeholder="base_url" value="${esc(m.base_url || "")}">
      <button class="ghost b-save">Save</button>
      <button class="ghost b-test">Test connection</button>
    </div>
    <div class="mrow-result hidden"></div>`}
  `;
  if (m.custom) {
    row.querySelector(".b-del").onclick = async () => {
      const resp = await fetch(`api/settings/models/${encodeURIComponent(m.name)}`,
                               { method: "DELETE" });
      if (resp.ok) { await loadModels(); openSettings(); }
    };
  }
  if (m.provider === "mock") return row;

  const result = row.querySelector(".mrow-result");
  const show = (ok, msg) => {
    result.textContent = (ok ? "✓ " : "✗ ") + msg;
    result.className = `mrow-result ${ok ? "ok" : "fail"}`;
  };
  row.querySelector(".b-save").onclick = async () => {
    const api_key = row.querySelector(".in-key").value.trim() || null;
    const base_url = row.querySelector(".in-url").value.trim() || null;
    if (!api_key && !base_url) { show(false, "Nothing to save"); return; }
    const resp = await fetch("api/settings/save", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name: m.name, api_key, base_url }),
    });
    if (!resp.ok) { show(false, await resp.text()); return; }
    const updated = await resp.json();
    show(true, `Saved${updated.key_set ? " · key " + updated.key_preview : ""}, effective immediately`);
    row.querySelector(".in-key").value = "";
  };
  row.querySelector(".b-test").onclick = async () => {
    show(true, "Testing…");
    const r = await (await fetch("api/settings/test", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name: m.name }),
    })).json();
    show(r.ok, r.message);
  };
  return row;
}

$("#settings-open").addEventListener("click", openSettings);
$("#settings-close").addEventListener("click", () => $("#settings").classList.add("hidden"));
$("#settings").addEventListener("click", (ev) => {
  if (ev.target === $("#settings")) $("#settings").classList.add("hidden");
});
document.addEventListener("keydown", (ev) => {
  if (ev.key === "Escape") $("#settings").classList.add("hidden");
});

/* ---------------- wire up ---------------- */
$("#run").addEventListener("click", runParse);
$("#input").addEventListener("keydown", (ev) => {
  if ((ev.metaKey || ev.ctrlKey) && ev.key === "Enter") runParse();
});
$("#download").addEventListener("click", () => {
  const blob = new Blob([JSON.stringify(graphData, null, 2)], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "omnisg-graph.json";
  a.click();
  URL.revokeObjectURL(a.href);
});
$("#relayout").addEventListener("click", () => { if (cy) cy.layout(layoutOpts()).run(); });

/* Zoom controls: zoom anchored at the viewport center */
function zoomBy(factor) {
  if (!cy) return;
  const container = $("#cy");
  cy.zoom({
    level: Math.min(3, Math.max(0.15, cy.zoom() * factor)),
    renderedPosition: { x: container.clientWidth / 2, y: container.clientHeight / 2 },
  });
}
$("#zoom-in").addEventListener("click", () => zoomBy(1.3));
$("#zoom-out").addEventListener("click", () => zoomBy(1 / 1.3));
$("#zoom-fit").addEventListener("click", () => {
  if (!cy) return;
  cy.fit(30);
  if (cy.zoom() > 1.15) { cy.zoom(1.15); cy.center(); }
});
$("#label-mode").addEventListener("click", (ev) => {
  const btn = ev.target.closest("button[data-mode]");
  if (!btn || btn.dataset.mode === labelMode) return;
  labelMode = btn.dataset.mode;
  document.querySelectorAll("#label-mode button")
    .forEach((b) => b.classList.toggle("on", b === btn));
  if (cy && graphData) {
    cy.nodes().forEach((cyNode) => {
      const node = graphData.nodes.find((n) => n.id === cyNode.id());
      if (node) cyNode.data("label", displayName(node));
    });
    cy.edges().forEach((cyEdge) => {
      const edge = graphData.edges.find((e) => e.id === cyEdge.id());
      if (edge) cyEdge.data("label", displayPredicate(edge));
    });
  }
  // Image mode: bbox top-left labels switch in sync
  document.querySelectorAll(".bbox").forEach((el) => {
    const node = graphData?.nodes.find((n) => n.id === el.dataset.node);
    const tag = el.querySelector(".btag");
    if (node && tag) tag.textContent = displayName(node);
  });
});
$("#copy-json").addEventListener("click", async () => {
  await navigator.clipboard.writeText(JSON.stringify(graphData, null, 2));
  const btn = $("#copy-json");
  btn.textContent = "Copied ✓";
  setTimeout(() => { btn.textContent = "Copy"; }, 1200);
});

loadModels().catch((e) => showError("Failed to load model list: " + e));
loadOperators().catch(() => {});
renderSamples();
loadMediaExamples();
