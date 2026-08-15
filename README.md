<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
    <img src="assets/logo.svg" alt="OmniSG" width="300">
  </picture>
</p>

<p align="center"><b>OmniSG — Omni-modal Scene Graph Platform</b><br>
任意模态输入（文本 / 图像 / 视频 / 3D 点云 / RGB-D），自动编排解析 pipeline，输出统一格式的 Scene Graph，并提供 Web 可视化、Python SDK/CLI 与内置评测。</p>

---

> 🚧 M1（骨架 + 文本 pipeline + Web demo）已完成；图像/视频/3D/评测在路上。完整设计见 [OmniSG-Design.md](OmniSG-Design.md)。

## 快速开始

```bash
conda create -n omnisg python=3.10 && conda activate omnisg
pip install -e ".[image]"          # [image] = torch/transformers，本地 SAM 分割
omnisg models download sam2        # SAM 2.1 权重 → checkpoints/sam2/（约 1.7GB）
omnisg serve                       # → http://127.0.0.1:8230，默认 mock 模型离线可跑
```

图像 grounding 算子在 [configs/config.yaml](configs/config.yaml) 的 `operators.image.ground` 切换：
`vlm_box_ground`（纯 API，无本地模型）/ `sam2_box_ground`（默认，VLM 框 + SAM2.1 精细 mask）/
`sam3_cascade`（SAM3 概念分割，需 facebook/sam3 访问获批 + `omnisg models download sam3`）。

接入真实模型（三种方式任选）：

1. **网页端**：右上角「⚙ API」→ 填 key（可改 base_url，第三方中转 / 本地 vLLM 都在这里配）→ 测试连接 → 保存，立即生效；
2. **CLI**：`omnisg config gpt-4o --key sk-xxx --base-url https://... --test`；
3. **文件**：`cp .env.example .env` 填入 `OPENAI_API_KEY` / `DASHSCOPE_API_KEY`（自动加载）。

以上 1/2 写入 `configs/models.local.yaml`（已 gitignore，勿提交）。新模型在 [configs/models.yaml](configs/models.yaml) 登记，`default` 字段改默认模型。

```bash
omnisg parse examples/text_demo.txt -o out.json --model gpt-4o
omnisg models               # 列出模型注册表
```

```python
from omnisg import parse
graph = parse("A young girl is feeding pigeons in the park.", model="gpt-4o")
print([n.label for n in graph.nodes])
graph.to_json("out.json")
```

测试：`pytest tests/`

## 品牌

- 标志：四段色谱弧（靛蓝→洋红）围合成 "O"，代表四种模态汇入同一场景图；环心为最小场景图。
- 资产：[assets/](assets/)（`logo.svg` / `logo-dark.svg` / `mark.svg` / `mark-dark.svg` / `favicon.svg`）。
- 主色 `#5552CE`；模态色谱 `#3D4DB7 → #6650D8 → #9153D1 → #BC55B4`（深色主题用亮阶变体）。
