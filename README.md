# Code Label Img
Multi-Agent Rich-Text Image Annotation via VLM Coding

![](./md_img/performance.png)

**核心思路**

传统图片信息抽取一般先通过 OCR 获取文本及其坐标，再编写启发式规则（如正则、关键词、位置关系）来匹配目标字段的内容与 bbox。这套流程虽然直观，但规则编写繁琐，且难以泛化到不同版式的图片。

VLM 的出现带来了新的可能：它擅长理解图片中的文字内容，但直接输出 bbox 的精度往往不尽如人意。然而，VLM 的代码生成能力非常强大——这恰好是突破口。

Code Label Img 的做法是：让 VLM 为每张图片**编写专属的提取代码**，而不是直接输出标注结果。代码从 OCR 结果中读取精确的文本坐标，利用 VLM 对图片内容的理解来定位目标字段，从而同时获得准确的字段内容与精准的 bbox。

具体实现上，系统由 **MasterAgent** 通过 ReAct 自主规划，按需调度三个子 Agent 协作完成：**ClarifyAgent** 澄清抽取需求，**CoderAgent** 编写专属提取代码，**ValidateAgent** 对照原图进行视觉验证。

![](./md_img/主流程图.png)


## 本项目能做什么

### 生成信息抽取模型的训练数据

端到端训练的 VLM 信息抽取模型准确率已经比较高（可达 95%–98%），但由于 VLM 的幻觉问题，当某个字段在图片中不存在时，其抽取错误的概率会非常高。本项目能低成本地生成带框的信息抽取标注数据，利用这些数据可以构造含缺失字段的训练样本。同时，将信息抽取流程从端到端换为两步走策略——先定位关键字段的 bbox，再提取对应的 value——从而降低幻觉影响，进一步提升准确率。

### 测试 VLM 的 coding 能力

目前的 benchmark 通常侧重纯语言编程能力。将本项目与信息抽取数据集结合，即可构建一个测试 VLM 基于视觉的 coding 能力的 benchmark。

## 安装


### 1. 安装 PaddlePaddle-GPU（使用飞桨官方源）

默认 CUDA 12.6（cu126）：

```bash
pip3 install paddlepaddle-gpu==3.1.1 -i https://www.paddlepaddle.org.cn/packages/stable/cu126/
```

CUDA 12.4（cu124）：

```bash
pip3 install paddlepaddle-gpu==3.1.1 -i https://www.paddlepaddle.org.cn/packages/stable/cu124/
```

> **注意**：必须使用飞桨官方源安装，其他源不提供最新版本的 paddlepaddle-gpu。

### 3. 安装项目及依赖

```bash
cd 到本项目 .toml 同级文件夹
pip install -e .
```

---

## 下载 PP-OCRv5 模型权重

项目需要 3 个 PaddleOCR 推理模型，下载后放到 `pp_weights/` 目录下并解压。

```
# 1. 文本检测模型 (PP-OCRv5_server_det)
https://paddle-model-ecology.bj.bcebos.com/paddlex/official_inference_model/paddle3.0.0/PP-OCRv5_server_det_infer.tar

# 2. 文本识别模型 (PP-OCRv5_server_rec)
https://paddle-model-ecology.bj.bcebos.com/paddlex/official_inference_model/paddle3.0.0/PP-OCRv5_server_rec_infer.tar

# 3. 文本方向分类模型 (PP-LCNet_x0_25_textline_ori)
https://paddle-model-ecology.bj.bcebos.com/paddlex/official_inference_model/paddle3.0.0/PP-LCNet_x0_25_textline_ori_infer.tar
```

### 下载后的目录结构

```
pp_weights/
├── PP-OCRv5_server_det/       # 文本检测模型
│   ├── inference.json          # 模型结构
│   ├── inference.pdiparams     # 模型权重
│   └── inference.yml           # 预处理/后处理配置
├── PP-OCRv5_server_rec/       # 文本识别模型
│   ├── inference.json
│   ├── inference.pdiparams
│   └── inference.yml
└── PP-LCNet_x0_25_textline_ori/  # 方向分类模型（可选）
    ├── inference.json
    ├── inference.pdiparams
    └── inference.yml
```

> 如果下载速度慢，也可从 [PaddleOCR GitHub Releases](https://github.com/PaddlePaddle/PaddleOCR/releases) 或 [HuggingFace](https://huggingface.co/PaddlePaddle) 下载。

---


## 使用方式

使用前需要先更改标注脚本中的通用LLM配置。系统支持三种标注模式，按交互程度从高到低排列：

### 1. 半自动标注

标注过程中可能会进行需求澄清，适用于精度要求非常高的情况。

- **步骤1**: ClarifyAgent 交互式澄清需求，通过提问优化字段描述
- **步骤2**: 并行标注图片，MasterAgent 在必要时可再次调用 ClarifyAgent 按图澄清

```bash
bash run_semi.sh
```

### 2. 自动化标注（推荐）

标注开始前 ClarifyAgent 会进行一次需求澄清（交互式优化字段描述），标注过程中全自动运行，不再进行额外交互。

- **步骤1**: ClarifyAgent 交互式澄清需求 → 生成 `default_requirements.json`
- **步骤2**: 并行标注图片，全自动完成

```bash
bash run_auto.sh
```

### 3. 先生成需求，再标注

先将需求澄清结果固化为 JSON 文件，再基于该 JSON 文件进行自动化标注。适合需求稳定、批量复用的场景。

- **步骤1**: 运行需求澄清，生成 `default_requirements.json`

  ```bash
  bash run_clarify.sh
  ```

- **步骤2**: 基于生成的 JSON 文件进行自动化标注

  ```bash
  bash run_with_req.sh
  ```


### 使用提示

- **推荐参数量较大的模型**：本项目对模型codeing能力需求较高，建议使用Qwen3.5-397B或者更高级别的闭源模型
- **使用高并发标注**：每张图片需经过多个 ReAct 步骤（多次 LLM 调用），建议将 `MAX_CONCURRENT_IMAGES` 设为 32 / 64 / 96，充分利用 GPU 并行能力加速标注
- **每次只标注一种类型的图片**：同一文件夹中放置同一类图片（如全部是增值税发票），有助于 ClarifyAgent 精准理解版式，提高标注准确率
- **可能存在幻觉问题**：标注准确率较高但不一定 100% 正确，VLM 可能存在幻觉，建议**人工抽检验证，并写一些简单的规则过滤错误的字段**
- **标注失败不会生成 label 文件**：如果标注轮次超过上限或大模型调用出错，该图片不会生成对应的 `_label.json` 文件，可通过 `.md` 日志排查原因

> **注意**：所有脚本均支持断点续传

## 标注产物

标注完成后，每张图片会在原图所在目录生成以下文件（以 `0.jpg` 为例）：

| 产物文件 | 说明 |
|---------|------|
| `default_requirements.json` | 全局标注需求文件（整个文件夹共享一份），由 ClarifyAgent 澄清生成，定义需要提取哪些字段及描述 |
| `0_label.json` | 标注结果文件，包含各字段的 `value`（文本值）和 `bbox`（坐标框） |
| `0_vis.jpg` | 标注可视化图，在原图上叠加不同颜色的标注框和字段名，便于人工核验 |
| `0.md` | 标注过程日志，记录每张图片的标注流程（OCR → 编码 → 验证 → 写入）及中间结果 |
| `0_ocr.json` | 原始 OCR 识别结果（结构化 JSON），含每个文本块的文字和坐标 |
| `0_ocr.jpg` | OCR 可视化图，展示原图上识别到的所有文本块位置 |
| `0_ocr_split.jpg` | OCR 拆分可视化图，展示经过冒号/中英文/括号拆分后的文本块 |


## 原理说明

本项目的核心思路是 **让 VLM（视觉大语言模型）来写代码完成图片标注**——将"信息抽取"转化为"编程任务"，利用 VLM 的代码生成与视觉理解能力替代OCR模板匹配或VLM直接生成结果。

系统采用 **React 自主规划** 多 Agent 协作流程：

![](./md_img/主流程图.png)

- **ClarifyAgent（需求澄清）**：观察样本图片，通过多轮对话澄清每个字段的提取规则（字段含义、位置特征、格式约束等），输出结构化需求文件 `default_requirements.json`
- **CoderAgent（代码生成）**：接收结构化 OCR 结果与标注需求，让 VLM 自动编写 Python 代码来匹配和提取目标字段的值及坐标（bbox），充分发挥 VLM 的代码生成能力

![](./md_img/coderagent.png)
- **ValidateAgent（视觉验证）**：对比原图与标注可视化图，逐字段校验 value 是否匹配、bbox 是否精准。验证不通过则反馈给 CoderAgent 重新生成，直至通过

![](./md_img/validateagent.png)

> **注意**：每张图片都会生成自己专属的标注代码，而非所有图片共用一套代码。不同图片的版式、字段位置可能不同，VLM 会根据每张图的 OCR 结果动态生成针对性的提取逻辑，确保标注的灵活性。

整个流程由 **MasterAgent** 通过 ReAct 范式统一编排调度，支持多轮迭代和按图澄清，兼顾标注的自动化与准确性。


## Authors

- Xuebin Zhao <hzau_zxb@foxmail.com>
- Jing Wang <justqdjing@gmail.com>


## Citation
```
@misc{CLIMG,
    title  = {Code Label Img: Multi-Agent Rich-Text Image Annotation via VLM Coding},
    author = {Xuebin Zhao and Jing Wang},
    month  = {April},
    year   = {2026},
    url    = {https://github.com/hzauzxb/code_label_img}
}
```


## References

- [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) — 百度飞桨 OCR 工具套件，本项目使用 PP-OCRv5 模型进行文字检测与识别
- [RapidOCR](https://github.com/RapidAI/RapidOCR) — 本项目参考RapidOCR的方法生成了逐字OCR标注
- [Qwen 3.5](https://github.com/QwenLM/Qwen) — 阿里通义千问大语言模型，本项目使用 Qwen 3.5 作为 VLM 后端驱动多 Agent 标注流程
- Demo 数据来自 [ICDAR 2023 SVRD](https://rrc.cvc.uab.es/?ch=21) 训练数据集