# OmniSG 产品设计文档

**任意模态在线场景图解析平台（Online Scene Graph Parser）**

版本：v0.1（设计稿） · 日期：2026-08-13 · 状态：待评审

---

## 1. 产品概述

### 1.1 一句话定位

用户输入**任意模态**的数据（文本 / 图像 / 视频 / 3D 点云），系统自动识别模态、自动编排解析 pipeline，输出**统一格式的 Scene Graph**，并在网页端进行模态原生的可视化（文本高亮 span、图像区域 mask、视频时序 track、3D 实例分割），同时提供本地安装、API/CLI 调用和完整的评测（evaluation）能力。

### 1.2 核心卖点

1. **Any-modality in, one graph out**：四种模态统一到一个 Scene Graph JSON schema，节点带模态原生的 grounding 信息。
2. **自动 pipeline 编排**：用户只需上传文件，系统自动检测模态并构建对应的算子（operator）流水线，前端可视化每一步的中间结果。
3. **Web + API 双形态**：既是 demo 展示平台，也是可 `pip install` 的研究工具库。
4. **内置评测**：网页端上传 GT 即出详细指标报告；命令行/代码同样可复现。

### 1.3 目标用户

| 用户 | 场景 | 使用形态 |
|---|---|---|
| 论文读者 / 审稿人 | 快速体验方法效果 | Web demo |
| 研究者 | 在自己的数据上跑解析、做对比实验 | 本地部署 + API/CLI |
| 下游开发者 | 把 scene graph 作为中间表示接入自己的系统 | Python SDK |
| 评测者 | 复现 / 对比指标 | 评测模块（Web + CLI） |

### 1.4 非目标（v1 不做）

- 多用户账号系统、云端持久化存储（单机 demo，job 结果存本地）
- 训练功能（只做推理与评测）
- 混合模态联合输入（图+文联合解析）——列为 v2 扩展方向

---

## 2. 统一场景图数据格式（核心 Schema）

所有 pipeline 的最终产物都是同一个 JSON 结构，这是整个系统的契约（contract），前端可视化、评测、SDK 全部围绕它构建。

```jsonc
{
  "meta": {
    "schema_version": "0.1",
    "modality": "image",              // text | image | video | pointcloud | rgbd（输出同为 3D graph）
    "source_file": "inputs/xxx.jpg",
    "pipeline": ["vlm_triplet", "dedup", "grounding_dino", "sam2"],
    "model": "gpt-4o",                // 本次解析所用 LLM/VLM（可溯源、可对比）
    "created_at": "2026-08-13T12:00:00Z"
  },
  "nodes": [
    {
      "id": "n0",
      "label": "person",              // 开放词表类别
      "attributes": ["red shirt"],    // 可选属性
      "confidence": 0.92,
      "grounding": {                  // 按模态四选一
        // text:  {"type": "text_span", "spans": [{"start": 10, "end": 15}]}
        // image: {"type": "image_region", "bbox": [x, y, w, h], "mask_rle": "..."}
        // video: {"type": "video_track", "time_range": [t0, t1],
        //         "track": [{"frame": 30, "bbox": [...], "mask_rle": "..."}]}
        // 3D:    {"type": "pc_segment", "bbox3d": {"center": [...], "size": [...], "rotation": [...]},
        //         "point_indices_uri": "results/{job}/n0_indices.npy"}
      }
    }
  ],
  "edges": [
    {
      "id": "e0",
      "subject": "n0",
      "predicate": "holding",
      "object": "n1",
      "confidence": 0.87,
      "time_range": [1.2, 4.5],       // 仅视频：关系成立的时间区间
      "evidence": {"text_span": {"start": 22, "end": 40}}  // 可选：关系来源
    }
  ]
}
```

设计要点：

- **grounding 与 graph 拓扑解耦**：节点/边先有语义（label、predicate），grounding 是附着信息，允许 grounding 失败但 graph 仍然完整（前端标灰未 ground 的节点）。
- **大体积数据外置**：mask 用 COCO RLE 编码内嵌；3D 点索引这种大数组存独立文件、JSON 里放 URI，保证 JSON 可读可传输。
- **一切带 confidence**：为评测中按置信度排序算 Recall@K 做准备。

---

## 3. 系统架构

```
┌─────────────────────────────  Web 前端 (Next.js)  ─────────────────────────────┐
│  上传页 → Pipeline 进度页（每步中间结果） → 结果页（媒体视图 ⇄ 图视图 联动）      │
│  评测页（上传 GT / 选指标 / 报告导出）                                          │
└──────────────────────────────────┬────────────────────────────────────────────┘
                                   │ REST API (JSON)
┌──────────────────────────────────▼────────────────────────────────────────────┐
│                          Backend (FastAPI, Python)                            │
│  ┌────────────┐  ┌──────────────┐  ┌───────────────┐  ┌────────────────────┐  │
│  │ Modality    │→│ Pipeline     │→│ Job Runner    │→│ Result Store        │  │
│  │ Detector    │  │ Planner      │  │ (async queue) │  │ (SQLite + files)   │  │
│  └────────────┘  └──────────────┘  └───────┬───────┘  └────────────────────┘  │
│                                            │                                   │
│                     ┌──────────────────────▼──────────────────────┐            │
│                     │        Operator Registry（算子注册表）        │            │
│                     │  llm_parse / vlm_triplet / dedup /           │            │
│                     │  grounding_dino / sam2 / sam2_video /        │            │
│                     │  pc_instseg / pc_label / spatial_rel ...     │            │
│                     └──────────────────────────────────────────────┘            │
└───────────────────────────────────────────────────────────────────────────────┘
         ▲                                    ▲
         │ Python SDK / CLI（不经过 HTTP，直接调 Planner + Runner）                │
```

### 3.1 关键设计决策

| 决策 | 选择 | 理由 |
|---|---|---|
| 后端框架 | FastAPI + PyTorch | 生态成熟，异步任务与 WebSocket 进度推送方便 |
| 任务队列 | 进程内 async 队列（v1），不引入 Redis/Celery | 单机 demo，降低本地安装门槛 |
| 元数据存储 | SQLite（job 表）+ 文件系统（`results/{job_id}/`） | 零配置 |
| 前端 | M1 为无构建静态页（FastAPI 直接托管，cytoscape 本地 vendor，离线可跑）；M2 起视 UI 复杂度评估是否迁移 Next.js + TypeScript | 降低本地安装门槛；避免 demo 前端引入 node 构建链 |
| 图可视化 | Cytoscape.js（或 React Flow） | 支持大图布局、节点样式定制、交互事件 |
| 3D 可视化 | Three.js（react-three-fiber） | 点云渲染 + 实例着色 + 3D bbox |
| LLM/VLM 接入 | **默认走 API**；统一"模型注册表"抽象（见 3.4），Web 端可按 job 选择模型（GPT / Qwen / InternVL / MiniCPM…），SDK/CLI 可直连本地模型端点 | 用户环境不同；模型清单可持续扩展 |

### 3.2 Pipeline = Operator DAG

每个 pipeline 由 YAML 模板定义，Planner 根据模态选模板，用户可在 config 覆盖任何一步的实现：

```yaml
# pipelines/image.yaml
name: image_default
steps:
  - id: triplet_gen      # 生成关系 triplet
    op: vlm_triplet      # 可替换为 sgg_model（闭集 SGG 模型）
  - id: dedup            # 剔除冗余关系
    op: llm_dedup
    depends_on: [triplet_gen]
  - id: grounding        # node grounding
    op: sam3_cascade     # SAM3 直出，质检不过 → GroundingDINO+SAM3 回退
    depends_on: [dedup]
```

每个 operator 遵循统一接口：`run(context) -> context`，context 里逐步累积 nodes/edges/grounding。**每步的输出都会落盘**，前端进度页可展示中间结果（例如"去冗余前 32 条关系 → 去冗余后 14 条"），这是 demo 的展示亮点，也方便 debug。

### 3.3 模态自动检测

```
扩展名/MIME 嗅探 →  .txt/.md/纯文本粘贴 → text
                    .jpg/.png/.webp     → image
                    .mp4/.mov/.avi      → video
                    .ply/.pcd/.las/.npy → pointcloud
                    目录/zip 内含 color/ + depth/（+ intrinsics/poses，ScanNet 风格）→ rgbd
兜底：文件头 magic bytes；检测失败时前端让用户手动指定。
```

### 3.4 模型接入层（Model Registry）

LLM/VLM 是所有 pipeline 的公共依赖，单独抽一层，设计目标：**默认走 API、Web 端按 job 可选、本地端点即插即用、后续加模型零代码**。

- **统一客户端**：绝大多数模型服务（OpenAI、DashScope-Qwen、以及 vLLM / LMDeploy / SGLang 部署的 InternVL、MiniCPM-V 等本地模型）都提供 **OpenAI-compatible 接口**，因此客户端只需一套 OpenAI 协议实现 + 少数特例 adapter（如 Anthropic）。每个模型即注册表中的一条记录：

```yaml
# configs/models.yaml —— 加模型 = 加一条记录，无需改代码
models:
  - name: gpt-4o            # 展示名，Web 下拉框显示
    provider: openai
    model_id: gpt-4o
    api_key: ${OPENAI_API_KEY}
    capabilities: [text, vision]
  - name: qwen2.5-vl-72b
    provider: openai_compat
    base_url: https://dashscope.aliyuncs.com/compatible-mode/v1
    model_id: qwen2.5-vl-72b-instruct
    api_key: ${DASHSCOPE_API_KEY}
    capabilities: [text, vision]
  - name: internvl-local     # 本地 lmdeploy/vllm 起的服务，SDK/CLI 场景
    provider: openai_compat
    base_url: http://localhost:23333/v1
    model_id: internvl3-8b
    capabilities: [text, vision]
default: gpt-4o
```

- **Web 端**：上传页提供模型下拉框（列出注册表中具备所需 capability 的模型），选择随 job 参数传入，逐 job 生效；`GET /api/models` 返回可选清单。另有「⚙ API」配置界面：逐模型填 key / 改 base_url（支持第三方中转与本地端点）、测试连通，写入 `configs/models.local.yaml`（本地覆盖层，gitignore），保存即生效；公网部署时应禁用该组端点。
- **SDK/CLI**：`parse("x.jpg", model="internvl-local")` 或 `--model internvl-local`；本地模型只需用户自己起一个 OpenAI-compatible 服务并在 `models.yaml` 登记。
- **capability 校验**：视频/图像 pipeline 要求 `vision`；用户选了纯文本模型时前端直接禁用该选项并提示。
- **结果可溯源**：所用模型写入结果 JSON 的 `meta`（评测对比不同模型时需要）。

---

## 4. 各模态 Pipeline 设计

### 4.1 文本

| 步骤 | 方法 |
|---|---|
| 1. LLM 结构化解析 | 单次（长文本分段）调用 LLM，structured output / function calling 输出：实体（label、attributes、**字符 span `[start, end)`**）、关系 triplets（含关系来源 span） |
| 2. Span 对齐 | LLM 给的 offset 不可靠：后处理用 substring 匹配把 LLM 返回的原文片段重新精确对齐到字符位置；mention 找不到时（LLM 改写/幻觉）用实体 name/label 做**整词边界兜底匹配**；仍失败则 `grounding: null` |
| 3. 共指合并 | "the man … he …" 合并为同一节点，spans 里存多个区间 |
| 4. Span 校验（独立算子 `span_verify`） | 逐 span 检查边界有效性与非空切片，无效即移除；edge evidence 同样校验；输出 grounding 来源报告（mention 直配 / 兜底 / 未定位），在进度页可见 |

**可视化**：左右分栏。左侧原文**双层标注**——节点 = 彩色色块（颜色即身份，与 graph 同色），关系 evidence = 虚线下划线（低调，不与色块争抢）；右侧 graph。hover/点击双向联动：hover 图中边 ⇄ 原文下划线变实线；点击边 → 只保留该 triplet 的 evidence 与两端节点，底栏显示 subject —predicate→ object 详情。原文下方直接展示结果 JSON（可复制）。

**Prompt 设计要点**：要求输出实体的"原文片段"而非 offset（模型抄原文比数字符准确得多），offset 由后处理计算；predicate 要求归一化为动词短语原形。

### 4.2 图像

| 步骤 | 方法 | 备选 |
|---|---|---|
| 1. Triplet 生成 | VLM（GPT-4o / Qwen2.5-VL）开放词表生成：objects + attributes + relation triplets | 闭集 SGG 模型（如 PSG/OpenPSG 系）作为可切换 operator |
| 2. 关系去冗余 | 两层：① 规则层——predicate 同义归一化（同义词表 + embedding 相似度）、对称/逆关系去重（`A left of B` vs `B right of A` 留一条）；② LLM 层——给全部 triplets 让 LLM 剔除琐碎/冗余/不成立的关系 | 只跑规则层（快速模式） |
| 3. Node grounding | **级联策略（sam3_cascade）**：① 首选 **SAM3** 按 label 做 text-prompt 直接分割；② 逐节点质检——mask 为空 / confidence 低于阈值 / CLIP 裁剪区域与 label 相似度不一致 即判为"不准确"；③ 不合格节点回退 **GroundingDINO 检测出 box → box prompt 送 SAM3** 精分割；同类多实例时用 VLM 生成判别性描述（"左边穿红衣服的人"）再匹配 | SAM3 不可用时整体降级为 GroundingDINO + SAM2；M2 阶段A 先以 `vlm_box_ground`（VLM 直出 bbox）代位 |
| 4. 视觉精化（`rel_refine`） | grounding 之后把「节点+bbox+草稿关系」连同原图交回 VLM：① **关系精化**——用视觉证据把 "next to" 等笼统谓词换成真实发生的精确描述（leaning against / holding the leash of…）；② **命名精化**——label 保持粗类别（person），另产出细粒度 `raw_label`（elderly lady / young woman…）。**默认逐 pair 裁剪精读**（每条关系裁出两实体联合区域放大审视，一边一次调用并行）；`refine_batch: true` 切整图一次调用省钱模式。grounding 同理：默认逐实体独立定位，`grounding_batch: true` 切 batch | graph 展示提供 **label / raw** 双视图切换（文本模态 raw = 原文 span 表达；图像模态 raw = 细粒度命名） |

**可视化**：左侧图像 + 半透明 mask overlay（每节点一色），右侧 graph；点击联动；提供"只看某条关系"模式（高亮 subject/object 两个 mask + 连线）。

### 4.3 视频（精确路线，唯一模式 —— 2026-08-14 定稿）

**设计原则**：逐帧证据 + 时序聚合 + 稠密跟踪校准（tracklet-based）。不设"快速模式"——精度优先，成本靠"精确定位只做一次/仲裁全局缓存/粗框只用于身份匹配"控制。

| 步骤（算子） | 方法 |
|---|---|
| 1. `video_keyframes` | 自适应采样：候选帧扫描累计画面变化量，在**累计变化曲线的等分位**处取 `max_frames` 个关键帧（变化集中的片段分到更多帧；静止视频退化为均匀）。`video.sampling: uniform` 可切等距 |
| 2. `per_frame_sg` | 逐关键帧 image-based SG：每帧 **1 次** VLM 调用同时给出实体（含粗框 bbox_1000）+ 帧内关系，随后帧内去冗余（复用 rel_dedup 规则层）。粗框**只用于跨帧身份匹配**，不进最终 grounding |
| 3. `track_associate` | "检测 ↔ 传播"交替：SAM2 video propagation（transformers Sam2VideoModel，流式 memory bank）从上一关键帧传播到当前关键帧，传播 mask 与本帧检测粗框 **IoU 贪心匹配**（传播 mask 是最强跨帧身份证据，多实例不串）；未匹配 + 实体名对上 → **重新锚定**（漂移校正）；真正的新对象 → 首次出现帧做一次精确定位（`_locate_one` 表面代表点）后注册进 session；末关键帧后传播到片尾。逐实体精确定位调用量 ≈ 实体数。无 SAM2 权重时降级稀疏关联（实体名 → label+IoU） |
| 4. `temporal_aggregate` | 关系时序聚合：① **缺口容忍**（谓词中断 ≤ `gap_tolerance` 个关键帧视为连续，防 VLM 漏检碎裂 span）；② **变化仲裁**（相邻帧同 pair 谓词不同时拿两帧图像问 VLM"关系是否真变了"，答否则统一为规范谓词合并、答是则分裂成两条边；按 (谓词A,谓词B) 全局缓存）；③ 边置信度 = 区间内被观测关键帧占比 |
| 5. `span_recalibrate` | track 反推时间区间：node 可见区间 = track 中 mask 非空的时间范围（离场自动截断）；edge time_range 与两端 node 可见区间**取交集**。纯几何后处理 |

**成本账**（8 关键帧、N 实体、B 个变化边界）：8 次逐帧解析 + N 次精确定位 + ≤B 次仲裁 ≈ 十几次 VLM 调用；SAM2 传播为本地推理（MPS，内存超预算自动加大 stride）。

**可视化**：视频播放器 + 稠密 track **逐帧跟随**的 bbox/mask overlay（rAF 刷新；稀疏 track 自动退化为 ±1.2s 锚帧窗）；播放器下方双泳道——**实体在场区间** + **关系时间区间**，游标实时移动、点击跳转；右侧 graph 随播放淡化"当前时刻不成立的关系/不在场的实体"。

### 4.4 3D（双输入：纯彩色点云 / RGB-D 序列）

**已决策**：3D 同时支持两种输入，模态检测自动区分（见 3.3），走**不同的 pipeline**，但输出同一种 3D scene graph（grounding 均为重建点云上的 `pc_segment`），因此可视化与评测完全共用。

**路线 A（输入 = 纯彩色点云 .ply/.pcd）—— M5-a 已实现（2026-08-15 定稿）**

原设计的 Mask3D/OpenMask3D 依赖 MinkowskiEngine（CUDA-only），Mac 不可用，且闭集 3D 网络泛化差；已改为**"2D 基础模型搬 3D"**（SAM3D 式，零 CUDA 依赖）：

1. **`pc_load`**：读 .ply/.pcd（识别 3RScan 标注点云 objectId → GT 实例快速路径 = **上限模式**，把分割误差与命名/关系误差解耦）；确定性降采样。
2. **`pc_render_views`**：纯 numpy 点 splat 渲染 M 个虚拟视角（高仰角环绕 + 俯视；室内扫描无天花板可俯视看进室内），同时产出**像素→点索引映射**——2D mask 反投影回 3D 靠它，无需真实深度图。
3. **`pc_instance_seg`**（config pointcloud.seg，auto = gt > sam3 > geometric）：sam3 后端 = VLM 场景盘点出概念清单 → SAM3 逐概念在各视角分割 → 反投影成 3D 点集 → **跨视角点集 IoU 贪心融合**（多视角投票抑制单视角误差）；geometric 兜底 = 地面 slab 提取 + DBSCAN。
4. **`pc_label`**：每实例选投影像素最多的 K 个视角 crop → VLM 命名多数投票；**label = 3DSSG 160 类词表（闭集对齐可评测）/ raw_label = 自然语言细粒度**。
5. **`pc_relations`**（精度原则：能几何判定的绝不问 VLM）：几何谓词按 3DSSG 定义规则计算（standing on / supported by / attached to / inside / close by / bigger·smaller·higher·lower than / left·right·front·behind 场景系方位；墙-墙不构成支撑、墙体支撑记 attached to、close by 仅限非结构件）；接触关系可选 VLM 语义精化（lying on / hanging on / leaning against…）。**predicate = 3DSSG 定义 / raw_predicate = 自然语言变体**，与 label/raw 双粒度一致。
6. **`pc_build_graph`**：yaw-only 竖直 OBB（Box3D.rotation=[yaw]）+ 点索引 sidecar npz + viewer 二进制 artifacts（points/colors/instances.bin）。

注意：3RScan 标注 ply 的 RGB 是实例假色，真实 VLM 命名需 mesh.refined.obj 纹理采样（增强项）或走路线 B 的真实 RGB。

**路线 B（输入 = RGB-D 序列，含内参/位姿，ScanNet 风格目录或 zip）**：ConceptGraphs 思路，复用 2D 全套能力：

1. 在 RGB 流上跑（近似）video pipeline：VLM triplets + 去冗余 + sam3_cascade grounding + SAM2 跨帧关联；
2. 用 depth + 位姿把各帧 2D mask **反投影到 3D**，多帧观测按空间重叠聚合成 3D instance（同时完成跨帧同一物体合并）；
3. 空间关系仍用 3D 几何规则重算（比 2D 猜测更准），语义关系沿用 2D 阶段结果；
4. 附带产出重建点云作为可视化底图。

若输入无位姿，先跑轻量重建（如 DROID-SLAM / COLMAP）估计，或提示用户补充。

**路线 C（闭集，非默认）**：3DSSG 预训练关系模型。词表封闭，与平台"开放词表"定位不符，只作为可选 operator 供评测对比。

**可视化**：Three.js 点云查看器，instance 着色 + 可开关的 3D bbox + label 标牌；右侧 graph；点击节点 → 相机飞行聚焦该实例。

---

## 5. Web 前端设计

### 5.1 页面结构

```
/            首页：拖拽上传任意文件（或粘贴文本）→ 自动检测模态
             → 模型下拉框（GPT / Qwen / InternVL / MiniCPM…，来自 /api/models）→ 创建 job
/job/{id}    进度页：pipeline DAG 步骤图，实时状态（WebSocket），每步可展开看中间结果
/job/{id}/result   结果页（核心页面）：
             ┌─────────────────────┬───────────────────┐
             │   媒体视图（按模态）    │     Graph 视图      │
             │  文本高亮/图像mask/    │  Cytoscape 布局图   │
             │  视频播放器/3D viewer  │  节点=实体 边=关系   │
             └─────────────────────┴───────────────────┘
             底栏：JSON 下载 / 图片导出 / 发送到评测页
/eval        评测页：上传 prediction + GT（或选择已有 job）→ 勾选指标 → 报告
```

### 5.2 交互原则

- **双向联动**是全站核心交互：媒体视图 ⇄ graph 视图任何一侧的 hover/点击都同步高亮另一侧。
- **中间结果可见**：进度页每一步完成即推送该步产物（如去冗余前后的 triplet 列表 diff），让"自动构建 pipeline"这件事本身可被看见。
- 节点颜色在媒体视图和 graph 视图之间保持一致（颜色即身份）。
- 低置信度 / grounding 失败的节点降透明度显示，不隐藏。

---

## 6. API / SDK / CLI 设计

### 6.1 REST API

```
GET  /api/models               # 模型注册表清单（name + capabilities），供前端下拉框
POST /api/jobs                 # multipart 上传文件（或 {"text": "..."}），可带 model 与 pipeline 覆盖参数
                               # → {"job_id": "..."}
GET  /api/jobs/{id}            # 状态 + 每步进度
GET  /api/jobs/{id}/result     # 统一 Scene Graph JSON
GET  /api/jobs/{id}/artifacts/{step}   # 某步中间结果
GET  /api/datasets             # 内置数据集清单（vg150 / psg / gqa …）
POST /api/eval                 # {"pred": ..., "gt": ...} 或 {"pred": ..., "dataset": "vg150"}
                               # + "metrics": [...] → 指标报告
WS   /api/jobs/{id}/stream     # 进度推送
```

### 6.2 Python SDK（不经 HTTP，直接调内核）

```python
from omnisg import parse, load_config

graph = parse("demo.mp4")                        # 自动检测模态、自动 pipeline，默认模型
graph = parse("demo.jpg", model="internvl-local")  # 指定本地模型（models.yaml 中登记的名字）
graph = parse("scene.ply", config="my.yaml")     # 自定义算子/模型
graph.nodes, graph.edges                          # 结构化访问
graph.to_json("out.json")
graph.visualize("out.html")                       # 离线单文件 HTML 可视化（不起服务）

from omnisg.eval import evaluate
report = evaluate(pred="out.json", gt="gt.json", metrics="all")
report.to_markdown()
```

`graph.visualize()` 输出自包含 HTML（内嵌 JS + 数据），满足"不需要网页端、直接本地跑也能看结果"的需求。

### 6.3 CLI

```bash
omnisg parse input.jpg -o out.json [--config config.yaml] [--pipeline image_fast]
omnisg eval pred.json gt.json [--metrics recall@50,mrecall@50,grounding_iou] [--report report.html]
omnisg eval pred.json --dataset vg150     # 内置数据集模式：GT 平台自带
omnisg serve [--port 8000]        # 一条命令拉起 Web demo（前端静态文件已打包进 wheel）
omnisg models download [sam3|grounding_dino|mask3d|all]   # 权重下载
omnisg datasets download [vg150|psg|gqa]                  # 内置评测数据集 GT 下载
```

---

## 7. 本地安装与部署

```bash
conda create -n omnisg python=3.10 && conda activate omnisg
pip install -e .                    # 或 pip install omnisg
omnisg models download all        # 权重下载到 ~/.cache/omnisg/（可配置）
cp config.example.yaml config.yaml  # 填 LLM key 或本地模型端点
omnisg serve
```

`config.yaml` 关键项：

```yaml
llm:
  registry: configs/models.yaml   # 模型注册表（见 3.4），default 字段指定默认模型
operators:
  grounding: sam3_cascade # sam3 直出 + DINO 回退 | grounding_dino+sam2（降级）
  pc_instseg: mask3d
device: cuda:0
weights_dir: ~/.cache/omnisg
```

另提供 `Dockerfile`（CUDA base image）作为环境兜底。**依赖分层安装**：`pip install omnisg[text]`（无重模型，仅 LLM 解析，CPU 可跑）→ `[image]` → `[video]` → `[3d]` → `[all]`，让只想跑文本 demo 的用户不必装 3D 全家桶。

---

## 8. 评测模块

### 8.1 指标体系（默认全输出，可勾选子集）

| 类别 | 指标 | 说明 |
|---|---|---|
| Triplet 召回 | **Recall@K**（K=20/50/100） | 按 confidence 排序，经典 SGG 协议 |
| | **mean Recall@K** | 按 predicate 分组平均，反映长尾表现 |
| | zero-shot Recall@K | GT 中训练未见组合（如提供 seen 词表） |
| Predicate | predicate accuracy / 混淆矩阵 | 给定正确 subject/object 配对时 |
| Node | node label P / R / F1 | 开放词表下支持**软匹配**（见下） |
| Grounding | text: span 级 P/R/F1；image/video: mask/box IoU、AP@0.5；video 另有 track-level（tube IoU）；3D: 3D IoU@0.25/0.5 | 按模态自动选择 |
| 图整体 | triplet F1、graph edit distance（可选，小图才算） | |

**开放词表匹配策略**（关键设计）：预测 `label="man"` vs GT `"person"` 不应算错。匹配模式三档，评测时可选：`exact` / `synset`（WordNet 同义集）/ `soft`（sentence embedding 相似度 ≥ 阈值，默认 0.9）。报告中注明所用模式。

### 8.2 两种评测模式

**模式一：自定义数据**——用户同时上传 `gold.json`（GT）+ `pred.json`，格式即第 2 节 schema（附格式说明与样例下载）。

**模式二：内置经典数据集**——平台自带代表性数据集的 GT 与元数据（predicate/object 词表、标准 split、文献评测协议），首批支持：

| 数据集 | 模态 | 说明 |
|---|---|---|
| **VG-150** | image | 经典 SGG 基准，150 类 objects / 50 类 predicates |
| **PSG** | image | 全景分割级 grounding，可同时评 mask IoU |
| **GQA** | image | VG 系 scene graph，词表更大 |

用户**只需选择数据集名 + 上传自己的 prediction 文件**，即可得到完整评测结果——GT 无需上传。附带收益：内置词表让闭集协议下的 R@K 与文献数字直接可比（开放词表软匹配作为附加列）。数据集 GT 以转换后的统一 schema 打包分发（`omnisg datasets download vg150`），转换脚本在 `eval/converters/` 开源，后续数据集（Action Genome、3DSSG…）按同一机制扩展。

**Prediction 对齐约定**：内置模式下 pred 文件按 `image_id` 与 GT 对齐（提供 per-dataset 的 id 映射说明与 pred 样例文件）。

### 8.3 Web 端评测

- 入口一：评测页——选"模式一"上传 gold+pred，或选"模式二"从下拉框选数据集名 + 只传 pred。
- 入口二：任意 job 结果页点"评测"，只需再传 GT。
- 输出：总表 + per-predicate 明细表 + 混淆矩阵热力图 + **逐样本 case 查看器**（点某个 FN triplet → 在媒体视图里高亮它，直观看漏在哪）。
- 导出：CSV / JSON / 自包含 HTML 报告。

### 8.4 代码端

`omnisg.eval.evaluate()` 与 CLI `omnisg eval`（见第 6 节；内置数据集模式：`omnisg eval pred.json --dataset vg150`），保证 Web 端表格与脚本输出数字**完全一致**（同一套实现，Web 只是壳）。

---

## 9. 代码仓库结构（规划）

```
omnisg/
├── omnisg/
│   ├── core/            # schema (pydantic 模型)、context、planner、runner
│   ├── operators/       # 每个算子一个模块：text_llm.py, vlm_triplet.py, dedup.py,
│   │                    # grounding.py(sam3/dino+sam2), sam2_video.py, pc_instseg.py, pc_relation.py
│   ├── llm/             # llm_client 抽象（openai/anthropic/vllm）
│   ├── eval/            # metrics 实现 + matcher（exact/synset/soft）+ report
│   ├── viz/             # 离线 HTML 可视化模板
│   ├── server/          # FastAPI app
│   └── cli.py
├── pipelines/           # *.yaml pipeline 模板
├── web/                 # Next.js 前端
├── configs/             # config.example.yaml
├── examples/            # 每个模态一个最小可跑样例（含样例数据 + GT）
├── tests/
└── docs/
```

---

## 10. 里程碑

| 阶段 | 内容 | 验收标准 |
|---|---|---|
| **M1 骨架 + 文本** ✅ 2026-08-13 | schema/planner/runner/registry、文本 pipeline、Web 上传→进度→结果页（文本高亮 + graph 联动）、SDK `parse()` | 粘贴一段文本，30s 内看到可交互 graph（mock 模型离线可跑，已验收） |
| **M2 图像** 阶段A ✅ 2026-08-13 | 阶段A：VLM triplet → 规则去冗余（同义/重复/逆关系）→ VLM bbox grounding + 图像上传与 bbox 可视化联动（仅需 API key）；阶段B（SAM2.1 路线 ✅ 已真机验收 2026-08-13；SAM3 待访问审批）：`sam2_box_ground` 已上线为默认 ground 算子——VLM 逐实体框提示 + SAM 2.1 hiera-large（transformers，MPS 实测：加载 ~10s，常驻后单图前向 ~2s）批量出精细 mask，bbox 收紧为 mask 外接框；sam3_cascade 已实现——transformers 集成（Mac MPS/CUDA/CPU），SAM3 概念分割直出实例 mask（score 质检）→ 同类多实体用 VLM 粗框 IoU 消歧 → 找不到的实体回退 VLM bbox（此处以 VLM bbox 替代原设计的 DINO 回退，零额外模型）；mask 以纯 Python COCO RLE 入库，前端 canvas 叠加渲染。facebook/sam3 为 HF gated 仓库，需用户同意许可 + HF_TOKEN | 阶段A：上传图像出带 bbox 的 graph（已验收）；阶段B：mask 级 grounding（代码就绪，待权重） |
| **M3 评测** 核心 ✅ 2026-08-13 | 已完成：指标全家桶（Recall@K/mRecall/predicate acc+混淆矩阵/node P·R·F1/grounding IoU 含 mask 与 span）、开放词表三档匹配（exact / synset·含2跳上位词 / soft·embedding）、`omnisg eval` CLI（json/md/csv 报告）、Web 评测页（上传 gold+pred、勾选指标、混淆热力表、CSV/JSON 导出、示例数据一键载入）——Web 与 CLI 同一实现，数字已验证一致。已补：**四档评测协议**（phrase label 级 / SGDet / SGCls / PredCls——定位协议按 grounding IoU≥0.5 贪心建立节点对应）、**closed-vocab 支持**（match=closed 严格相等 + 词表文件出 OOV 率）、GQA 转换器（converters/gqa.py）与采样扰动脚本。待接入：VG-150/PSG GT 打包、逐样本 case 查看器、zero-shot recall、匈牙利匹配与 graph-constraint 选项 | 对样例数据出完整报告，Web 与 CLI 数字一致（✅ 已验收） |
| **M4 视频** ✅ 2026-08-14（精确路线定稿） | 阶段A（多帧一次解析 + 锚帧稀疏 track）已被阶段B **整体替换**为精确路线（唯一模式，无 fast/precise 之分，见 §4.3）：`video_keyframes`（自适应采样：累计变化等分位）→ `per_frame_sg`（逐关键帧 SG，每帧 1 次调用含粗框）→ `track_associate`（SAM2 video propagation 稠密逐帧 track；"检测↔传播"IoU 交替匹配 + 同名重锚定；无权重降级稀疏关联）→ `temporal_aggregate`（缺口桥接 + 谓词变化 VLM 仲裁·全局缓存 + support 置信度）→ `span_recalibrate`（track 反推 node 在场区间、edge 区间取交集）。前端：稠密 track 逐帧跟随 bbox/mask（rAF）、实体在场 + 关系区间双泳道、graph 淡化不在场实体/不成立关系 | mock 端到端（仲裁统一 carrying→holding、时序 holding<throwing<chasing）+ 真实 36s 视频稠密 track（✅ 已实测） |
| **M5 3D** 路线A ✅ 2026-08-15 | M5-a（纯点云）已完成：`pc_load`（.ply/.pcd，识别 3RScan objectId → GT 上限模式）→ `pc_render_views`（纯 numpy 点 splat 多视角渲染 + 像素→点索引映射，零 CUDA 依赖）→ `pc_instance_seg`（三后端：gt / sam3 多视角概念分割反投影融合 / geometric 兜底；Mask3D 路线因 MinkowskiEngine CUDA-only 弃用，改走"2D 基础模型搬 3D"）→ `pc_label`（最佳可见视角 crop VLM 投票；label=3DSSG 160 类词表 / raw_label=自然语言）→ `pc_relations`（几何谓词按 3DSSG 定义规则计算：standing on/supported by/attached to/inside/close by/比较级/场景系方位；raw_predicate=自然语言变体；接触关系 VLM 语义精化可选）→ `pc_build_graph`（yaw-only OBB + 点索引 sidecar npz + viewer 二进制 artifacts）。前端：Three.js 点云 viewer（vendored r128，实例色/原色切换、OBB 线框、点选实例 ⇄ graph 联动）；graph 的 label/raw 切换同时作用于节点名与边谓词。待做 M5-b：RGB-D 路线（反投影融合，尾部共用）；M5-c：3DSSG 评测 converter；注意 3RScan 标注 ply 的 RGB 是实例假色，真实 VLM 命名需 mesh 纹理采样或走路线B | 5 个 3RScan 示例场景出 3D graph 并可视化（✅ GT 模式 ~6s/场景实测；45 测试全绿） |
| **M6 发布** | 打包 pip、Dockerfile、文档、examples、离线 HTML 可视化 | 新机器按 README 30 分钟内跑通 |

评测模块提前到 M3（在视频/3D 之前）：有了评测才能在开发 M4/M5 时量化迭代。

---

## 11. 风险与开放问题

| # | 问题 | 建议 |
|---|---|---|
| 1 | ~~LLM 依赖~~ **已决策**：默认走 API，Web 端按 job 下拉选模型（GPT/Qwen/InternVL/MiniCPM…，注册表可扩展）；SDK/CLI 可直连本地 OpenAI-compatible 端点（见 3.4） | 公开 demo 站可内置限额 key |
| 2 | ~~grounding 路线~~ **已决策**：级联策略——SAM3 text-prompt 直出优先，逐节点质检不过关时回退 GroundingDINO box + SAM3 精分割（见 4.2） | 质检阈值（confidence / CLIP 相似度）需在样例集上标定；SAM3 权重不可用时整体降级 DINO+SAM2 |
| 3 | ~~3D 输入范围~~ **已决策**：双输入——纯彩色点云走路线 A，RGB-D 序列走路线 B（见 4.4），输出统一 3D graph | RGB-D 无位姿时需 SLAM 兜底，实现量较大，可放 M5 后半段 |
| 4 | **在线 demo 的算力**：视频/3D 单 job 可能数分钟 GPU | v1 先本地部署为主；公开 demo 可限制时长/分辨率 + 排队 |
| 5 | ~~评测数据集~~ **已决策**：双模式——用户自传 gold+pred；内置数据集首批 **VG-150 / PSG / GQA**，选数据集名+传 pred 即可评测（见 8.2） | GQA/VG 许可证允许再分发 GT 需确认，否则改为"用户放原始标注文件、平台现场转换" |
| 6 | ~~平台命名~~ **已决策**：**OmniSG**（Omni-modal Scene Graph）。PyPI `omnisg` 空闲；GitHub 用户名 `omnisg` 被闲置账号占用，但仓库可命名 `<你的账号>/OmniSG`，不受影响 | 品牌资产见 `assets/`；主视觉配色为靛蓝→洋红同族色谱（避开 Google 四色联想） |

---

## 12. 下一步

1. 所有决策点已确定：平台定名 **OmniSG**、模型接入（3.4）、图像 grounding 级联（4.2）、3D 双输入（4.4）、评测双模式与内置数据集 VG-150/PSG/GQA（8.2）。
2. 按 M1 开始实现：先落 schema（pydantic）+ planner/runner 骨架 + 文本 pipeline + 最小 Web 页面。
