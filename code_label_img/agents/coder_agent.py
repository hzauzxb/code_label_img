"""CoderAgent - 编写代码分析图片并生成标注"""

import json
import logging
from typing import Optional

from code_label_img.config import Config
from code_label_img.llm.client import LLMClient
from code_label_img.tools.coder_tools import CoderToolHandler, get_coder_tools_schema
from code_label_img.utils import encode_image_to_data_url

logger = logging.getLogger(__name__)

CODER_SYSTEM_PROMPT = """你是一个信息抽取标注助手（CoderAgent）。你的任务是为当前这张图片编写一个 **一次性的信息抽取标注函数**（one-time function），无需考虑其他版式或泛化能力。

你可以在对话中直接看到图片内容，结合视觉理解来编写更精准的标注代码。

## 核心任务

从图片中抽取关键字段的信息。

标注需求是一个扁平字典，格式为 `{"字段名": "标注要求", ...}`：
- key 是标注字段的中文名
- value 是该字段的标注要求（如字段含义、格式规则等）

输出格式固定为：
```json
{
  "字段A": {"value": "示例值", "bbox": [10, 20, 200, 60]},
  "字段B": {"value": "2025-01-01", "bbox": [300, 100, 500, 130]},
  "字段C": {"value": "1234.56", "bbox": [400, 200, 550, 230]},
  ...
}
```
- 每个 key 必须是需求中指定的中文名，与 `default_requirements.json` 的 key 完全一致
- value 为对象，包含 `value`（字段文本内容，**必须是字符串**，数字类型需转为字符串格式如 `"1234.56"`）和 `bbox`（字段在图片中的坐标 [左上x, 左上y, 右下x, 右下y]）
- 如果某个字段在图片中不存在或为空，**不要输出该字段**
- `bbox` 坐标必须是整数
- **bbox 只圈出 `value` 对应的文字区域**，不包含字段名 key

### 换行文字处理规则
- 如果某个字段的 value 在原图中跨多行（如长文本、多行内容等），将多行合并为一个标注：
  - **bbox**：取所有行的外接矩形（union），即 min(x1), min(y1), max(x2), max(y2)
  - **value**：将所有行的文字拼接，去掉换行符（`\n`、`\r`），连续拼接即可（无需添加空格）
- 示例：OCR 识别到 "珠海鑫怡建筑劳务"（第1行）和 "有限公司"（第2行），合并为 `{"value": "珠海鑫怡建筑劳务有限公司", "bbox": [第1行+第2行的union]}`

## 函数签名（必须严格遵守）

```python
def label(image_path: str, ocr_result: list) -> dict:
    ...
    return result   # 格式: {"字段名": {"value": "...", "bbox": [x1, y1, x2, y2]}, ...}
```

- `image_path`：当前图片的原始路径（runner 会传入实参）
- `ocr_result`：已解析的 OCR 结果 list，典型结构：
  ```json
  [
    {"text": "安徽农金", "bbox": [77, 1, 210, 36]},
    ...
  ]
  ```
  - 每个元素是一个文本块，含 `text`（文字）、`bbox`（坐标）
  - 可直接遍历此 list 获取每个文本块信息进行定位
- 返回值：固定格式的 dict，由 runner 自动 print，不要自己 print

## 代码要求

- 只定义一个顶层函数 `label`，**不要在函数外面写业务逻辑**
- **不要自己调用 label() 也不要 print**，runner 会负责调用与输出
- 可在文件顶部写 `import` 语句（PIL/Pillow、OpenCV、numpy 等）
- 函数内可用 OpenCV 从 `image_path` 读取图片元信息与像素
- 可使用 OpenCV 提取图片特征辅助定位，如：
  * 轮廓提取（findContours）—— 检测边界框、表格线、区域划分
  * 颜色特征（颜色分布、直方图）
  * 边缘检测（Canny）、角点检测等
- 可以直接遍历 `ocr_result` 列表获取每个文本块的文字与 bbox 做定位

## 示例骨架

```python
import json
from PIL import Image

def label(image_path: str, ocr_result: list) -> dict:
    img = Image.open(image_path)
    # ocr_result 是 list，直接遍历获取每个文本块的 text 和 bbox
    for block in ocr_result:
        text = block.get("text", "")
        bbox = block.get("bbox", [])
        # ... 业务逻辑 ...
    return {"字段名": {"value": "示例值", "bbox": [10, 20, 200, 60]}}
```

## 失败处理

- 仔细阅读错误信息
- 修正代码后重新调用 write_and_run_code
- 重试次数由编排器控制

## 注意事项

- 本函数仅针对当前这张图片，不需要考虑其他图片的版式兼容
- 你能看到图片，可以先用视觉理解版式结构，再编写定位代码
- 如果 OCR 文本和 bbox 提供了额外信息，善加利用
- 返回的 dict 键名必须使用需求中指定的字段名
"""


class CoderAgent:
    """代码标注Agent - 状态化单次调用

    每次 label() 调用只做 1 次 LLM + 1 次工具执行。
    失败时保留消息上下文，由 MasterAgent 的 ReAct 步数驱动重试，
    不再内部自循环。
    """

    def __init__(
        self,
        llm_client: Optional[LLMClient] = None,
        config: Optional[Config] = None,
        enable_thinking: Optional[bool] = None,
    ):
        self.config = config or Config()
        self.llm = llm_client or LLMClient(self.config)
        self.tool_handler = CoderToolHandler()
        self._initialized = False
        self.messages = []
        self._last_code: Optional[str] = None  # 缓存上一次成功执行的代码，用于验证失败重试
        # 当前 Agent 的 think 开关（未指定时回退到 Config 的 CODER_ENABLE_THINKING）
        self.enable_thinking = enable_thinking if enable_thinking is not None else self.config.CODER_ENABLE_THINKING

    def reset(self):
        """重置状态，开始新图片标注前调用（顺便清理 tmp 中当前图片的代码文件）"""
        try:
            self.tool_handler.cleanup()
        except Exception as e:
            logger.warning(f"[CoderAgent] 清理 tmp 代码文件失败: {e}")
        self.tool_handler.set_image(None)
        self.tool_handler.set_ocr_result(None)
        self._initialized = False
        self.messages = []
        self._last_code = None
        logger.info("[CoderAgent] 状态已重置")

    def _init_messages(self, image_path: str, requirement: dict, ocr_result: Optional[list] = None, validation_feedback: str = ""):
        """初始化消息上下文（仅首调）

        ocr_result 必须是结构化 list（每个元素 dict 含 text/bbox/confidence），
        由 MasterAgent 直接注入，避免 LLM 中转导致元素退化为字符串。
        """
        # 绑定当前图片到工具处理器（用于代码文件命名与清理）
        self.tool_handler.set_image(image_path)

        # 直接将结构化 list 注入工具处理器（作为 label() 函数的 ocr_result 实参）
        self.tool_handler.set_ocr_result(ocr_result)

        # 给 LLM 看的文本仍由结构化 list 序列化生成（供视觉 + OCR 联合推理）
        ocr_for_llm = [{k: v for k, v in item.items() if k in ("text", "bbox")} for item in ocr_result] if ocr_result else []
        ocr_text = json.dumps(ocr_for_llm, ensure_ascii=False) if ocr_for_llm else ""

        requirement_str = json.dumps(requirement, ensure_ascii=False, indent=2)
        prompt = f"""请为当前这张图片编写一个一次性的标注函数。

函数签名必须为：
```python
def label(image_path: str, ocr_result: list) -> dict:
    ...
    return result
```

调用时 runner 会传入以下实参：
- image_path = {image_path!r}
- ocr_result = 下方 OCR 结果（结构化 list of dict，每项含 text/bbox 字段）

标注需求:
{requirement_str}
"""
        if ocr_text:
            prompt += f"""
将作为 ocr_result 传入的 OCR 结果（结构化 list，由系统直接注入子进程，未经 LLM 中转）：
{ocr_text}
"""
        if self._last_code:
            prompt += f"""

## 上一次的标注代码（仅供参考，请分析问题并优化）
```python
{self._last_code}
```
"""
        if validation_feedback:
            prompt += f"""

## 上一次验证的反馈
{validation_feedback}
"""
        prompt += """
请直接调用 write_and_run_code 提交代码。提醒：
- 只写一个顶层函数 label，不要自己调用 label() 也不要 print（runner 会负责执行与输出）
- 可以在文件顶部写 import 语句（PIL、cv2、numpy 等）
- 函数返回的 dict 必须严格符合需求中指定的字段名（即需求扁平字典的所有 key）
"""

        self.messages = [
            {"role": "system", "content": CODER_SYSTEM_PROMPT},
        ]

        # 嵌入图片到第一条用户消息
        user_content = [{"type": "text", "text": prompt}]
        try:
            image_data_url = encode_image_to_data_url(image_path)
            user_content.append({"type": "text", "text": "\n**需要标注的原图：**\n"})
            user_content.append({"type": "image_url", "image_url": {"url": image_data_url}})
            logger.info(f"[CoderAgent] 已嵌入图片: {image_path}")
        except Exception as e:
            logger.warning(f"[CoderAgent] 嵌入图片失败，降级为纯文本: {e}")
        self.messages.append({"role": "user", "content": user_content})

    def label(self, image_path: str, requirement: dict, ocr_result: Optional[list] = None, validation_feedback: str = "") -> dict:
        """对图片进行标注（每次调用只做 1 次 LLM + 1 次工具执行）

        首次调用时初始化消息上下文；失败时保留上下文供 MasterAgent 驱动重试。
        重试消耗 MasterAgent 的 ReAct 步数，受 MASTER_MAX_STEPS 约束。

        Args:
            ocr_result: 结构化 OCR 结果 list（每项 dict 含 text/bbox）。
                由 MasterAgent 直接注入，绕过 LLM 中转避免元素退化为字符串。
            validation_feedback: 上一次验证的反馈信息，注入到重置后的消息上下文中。
        """
        # 首次调用：初始化消息
        if not self._initialized:
            self._init_messages(image_path, requirement, ocr_result, validation_feedback)
            self._initialized = True

        tools = get_coder_tools_schema()
        logger.info(f"[CoderAgent] 生成标注代码（上下文 {len(self.messages)} 条消息）")
        # 1 次 LLM 调用（异常直接上浮，不重试，由 run() 标记失败）
        response = self.llm.chat(messages=self.messages, tools=tools, enable_thinking=self.enable_thinking)

        content = response.get("content", "")
        thinking = response.get("thinking", "")
        tool_calls = response.get("tool_calls", [])

        if not tool_calls:
            self.messages.append({"role": "assistant", "content": content})
            self.messages.append({
                "role": "user",
                "content": "请使用 write_and_run_code 工具来编写和执行代码。"
            })
            return {"error": "LLM 未调用工具", "retryable": True, "content": content, "thinking": thinking}

        # 处理工具调用
        for tc in tool_calls:
            tool_name = tc["function"]["name"]
            try:
                tool_args = json.loads(tc["function"]["arguments"]) if isinstance(
                    tc["function"]["arguments"], str
                ) else tc["function"]["arguments"]
            except json.JSONDecodeError:
                tool_args = {}

            result_str = self.tool_handler.handle(tool_name, tool_args)

            self.messages.append({"role": "assistant", "content": content})
            self.messages.append({
                "role": "user",
                "content": f"工具 {tool_name} 执行结果:\n{result_str}"
            })

            try:
                result = json.loads(result_str)
                if result.get("success") and "labels" in result:
                    logger.info("[CoderAgent] 标注生成成功")
                    code = result.get("code", "")
                    self.reset()
                    self._last_code = code  # 缓存本次代码，供验证失败重试时使用
                    return {
                        "labels": result["labels"],
                        "code": result.get("code", ""),
                        "execution_result": result.get("execution_result", ""),
                        "content": content,
                        "thinking": thinking,
                    }
                else:
                    error_msg = result.get("error", "未知错误")
                    logger.warning(f"[CoderAgent] 代码执行失败: {error_msg}")
                    self.messages.append({
                        "role": "user",
                        "content": f"代码执行失败，错误信息:\n{error_msg}\n请修正代码后重试。"
                    })
                    return {
                        "error": error_msg,
                        "code": result.get("code", ""),
                        "retryable": True,
                        "content": content,
                        "thinking": thinking,
                    }
            except json.JSONDecodeError:
                logger.warning("[CoderAgent] 无法解析工具结果")
                self.messages.append({
                    "role": "user",
                    "content": f"工具结果无法解析为 JSON，请确保输出合法 JSON。\n原始结果:\n{result_str[:1000]}"
                })
                return {
                    "error": "工具结果无法解析为 JSON",
                    "raw_result": result_str[:500],
                    "retryable": True,
                    "content": content,
                    "thinking": thinking,
                }

        return {"error": "未产生有效结果", "retryable": True, "content": content, "thinking": thinking}
