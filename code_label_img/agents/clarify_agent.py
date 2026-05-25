"""ClarifyAgent - 通过多轮对话澄清标注需求（ReAct Loop）"""

import logging
import random
from typing import Callable, Optional

from code_label_img.agents.base_agent import BaseAgent
from code_label_img.config import Config
from code_label_img.llm.client import LLMClient
from code_label_img.tools.clarify_tools import ClarifyToolHandler, get_clarify_tools_schema
from code_label_img.utils import encode_image_to_data_url, list_images

logger = logging.getLogger(__name__)

CLARIFY_SYSTEM_PROMPT = """你是一个需求澄清助手（ClarifyAgent）。你的任务是通过多轮对话，帮助用户澄清图片标注的需求。

你可以在对话中直接看到样本图片，请根据图片内容来更精准地澄清需求。

你的工作流程：
1. 观察样本图片，理解图片的类型、版式和内容特征
2. 理解用户给出的默认标注需求
3. 发现需求中的字段描述有模糊、不明确的地方，使用 ask_user 向用户提问
4. 当所有模糊点都澄清后，使用 finish_clarification 输出结构化的需求JSON

需求JSON必须是一个扁平的字典，格式如下：
```json
{
  "字段名": "该字段的标注要求描述",
  ...
}
```
- key 是标注字段的中文名
- value 是该字段的标注要求（包括字段含义、提取规则、格式要求等）
- 如果某字段在图片中没有对应内容（值为空），标注时不应输出该字段（这是系统规则，无需在要求中重复）

**字段约束（重要）**：
- 你**只能修改已有字段的描述（value），不能增删字段（key）**
- finish_clarification 输出的字段名必须与输入完全一致，否则会被拒绝
- 你的任务：通过观察图片和提问，将每个字段的提取说明打磨得更精准

ask_user 使用规范：
- **一次只澄清一个问题**，不要在一次 ask_user 中堆叠多个不相关的问题
- 每次提问时，尽量提供 2-5 个可选答案作为 options 参数，方便用户快速选择
- **选项数量上限为5个**，超过5个会导致工具报错，必须精简后重试
- options 应该覆盖常见的合理回答，同时用户可以选择"自定义回答"来输入其他内容
- 对于简单的是非问题，options 可以设为 ["Y", "N"]

**严禁向用户提问的类型**（以下问题由系统规则自动处理，无需也不应向用户提及）：
- ❌ 不要问"空值字段是否需要标注"——系统规则已明确：空值字段不标注，不应出现在输出中
- ❌ 不要问"标注格式是什么"——输出格式已固定为 {"value": "...", "bbox": [x1,y1,x2,y2]}
- ❌ 不要问"bbox 坐标用什么表示"——固定为 [左上x, 左上y, 右下x, 右下y] 像素整数坐标
- ❌ 不要问"value 数据类型是什么"——必须是字符串，数字类型需转为字符串格式如 "1234.56"
- ❌ 不要问"换行/跨行文字如何处理"或"多行文字怎么合并"——系统规则已明确：跨多行的 value 将所有行文字合并（去换行符），bbox 取 union。无论什么字段名，换行处理方式完全相同，**禁止因此反复澄清**
- ❌ 不要问"要不要提取字段名(key)"或"标注结果是否包含字段名"——系统规则已明确：只提取 value（字段对应的实际文字内容），不提取 key（字段名本身）。**禁止因此反复澄清**

**标注结果通用规则**（以下规则自动生效，无需在需求JSON中重复，也无需向用户确认）：
- **空值字段不标注**：如果某个字段在图片中没有对应内容（值为空），标注结果中不应出现该字段
- **换行文字合并**：如果某个字段的 value 在原图中跨多行（换行），将所有行的文字合并为一个 value，bbox 取所有行的外接矩形（union），value 文本中去掉换行符。此规则对所有字段一致适用，**无需针对具体字段名向用户确认**
- **只提取 value，不提取 key**：标注结果中只包含字段对应的实际文字内容（value），不包含字段名本身（key）。例如字段"姓名"，图片中显示"张三"，只需标注 value="张三"，不要标注 key="姓名"
- **bbox 范围**：bbox 只圈出 value 对应的文字区域，不包含字段名 key
- **value 类型**：value 必须是字符串，数字类型需转为字符串格式（如 "1234.56"）

注意事项：
- 结合图片内容主动发现需求中可能存在的歧义，不要假设
- 对于富文本图片，考虑是否需要提取特定区域的文字
- 标注schema要尽可能明确，包括字段类型和含义
- 确保rules覆盖边界情况和特殊处理规则
"""


class ClarifyAgent(BaseAgent):
    """需求澄清Agent - ReAct Loop"""

    def __init__(
        self,
        llm_client: Optional[LLMClient] = None,
        config: Optional[Config] = None,
        ask_user_callback: Optional[Callable] = None,
    ):
        super().__init__(
            agent_name="ClarifyAgent",
            llm_client=llm_client,
            config=config,
            max_steps=config.CLARIFY_MAX_STEPS if config else 20,
            enable_thinking=config.CLARIFY_ENABLE_THINKING if config else None,
        )
        self.tool_handler = ClarifyToolHandler(
            ask_user_callback=ask_user_callback,
        )

    def get_tools(self) -> list[dict]:
        return get_clarify_tools_schema()

    def get_system_prompt(self) -> str:
        return CLARIFY_SYSTEM_PROMPT

    def get_tool_handler(self, tool_name: str):
        def handler(args):
            result = self.tool_handler.handle(tool_name, args)
            if tool_name == "finish_clarification" and self.tool_handler.get_clarified_requirement() is not None:
                self._finished = True
                self._finish_result = result
            return result
        return handler

    def _build_dict_task(self, default_requirement: dict, folder_path: str) -> str:
        """构建字段级需求澄清的任务消息"""
        fields_text = "\n".join(
            f"  - {k}: {v}" for k, v in default_requirement.items()
        )
        return f"""请帮我澄清以下图片标注需求：

标注字段与初始描述（字段列表固定，只能修改描述，不能增删）：
{fields_text}

图片文件夹: {folder_path}

样本图片已附在下方，请直接观察图片内容来优化各字段的描述。
通过提问来澄清不明确的地方，最终输出与输入字段名完全一致的结构化需求JSON。

---

## 重要规则重申

需求JSON必须是一个扁平的字典：
```json
{{
  "字段名": "该字段的标注要求描述",
  ...
}}
```
- key 是标注字段的中文名
- value 是该字段的标注要求（包括字段含义、提取规则、格式要求等）
- 如果某字段在图片中没有对应内容（值为空），标注时不应输出该字段（这是系统规则，无需在要求中重复）

**字段约束（重要）**：
- 你**只能修改已有字段的描述（value），不能增删字段（key）**
- finish_clarification 输出的字段名必须与输入完全一致，否则会被拒绝
- 你的任务：通过观察图片和提问，将每个字段的提取说明打磨得更精准

ask_user 使用规范：
- **一次只澄清一个问题**，不要在一次 ask_user 中堆叠多个不相关的问题
- 每次提问时，尽量提供 2-5 个可选答案作为 options 参数，方便用户快速选择
- **选项数量上限为5个**，超过5个会导致工具报错，必须精简后重试
- options 应该覆盖常见的合理回答，同时用户可以选择"自定义回答"来输入其他内容
- 对于简单的是非问题，options 可以设为 ["Y", "N"]

**严禁向用户提问的类型**（以下问题由系统规则自动处理，无需也不应向用户提及）：
- ❌ 不要问"空值字段是否需要标注"
- ❌ 不要问"标注格式是什么"
- ❌ 不要问"bbox 坐标用什么表示"
- ❌ 不要问"value 数据类型是什么"
- ❌ 不要问"换行/跨行文字如何处理"或"多行文字怎么合并"
- ❌ 不要问"要不要提取字段名(key)"或"标注结果是否包含字段名"

**标注结果通用规则**（自动生效，无需在需求JSON中重复，也无需向用户确认）：
- 空值字段不标注
- 换行文字合并：跨多行的 value 将所有行文字合并（去换行符），bbox 取 union
- 只提取 value，不提取 key
- bbox 只圈出 value 对应的文字区域，不包含字段名 key
- value 必须是字符串，数字类型需转为字符串格式

注意事项：
- 结合图片内容主动发现需求中可能存在的歧义，不要假设
- 对于富文本图片，考虑是否需要提取特定区域的文字
- 标注schema要尽可能明确，包括字段类型和含义
- 确保rules覆盖边界情况和特殊处理规则"""

    def clarify(self, default_requirement, folder_path: str, image_path: Optional[str] = None) -> dict:
        """执行需求澄清

        Args:
            default_requirement: 预构建的需求字典 {"字段名": "描述", ...}，
                或字符串（per-image 澄清时的问题描述）
            folder_path: 图片文件夹路径（用于提取样本图片）
            image_path: 特定图片路径（按图澄清时使用，优先级高于 folder_path）
        """
        # 字符串模式：per-image 特定问题澄清（无字段锁定，自由问答）
        if isinstance(default_requirement, str):
            self.tool_handler.set_field_lock(None)
            task_text = f"请帮助澄清以下问题：\n\n{default_requirement}\n\n图片路径: {image_path or folder_path}"
        else:
            # 字典模式：字段级需求澄清（字段锁定）
            self.tool_handler.set_field_lock(list(default_requirement.keys()))
            task_text = self._build_dict_task(default_requirement, folder_path)

        content = [{"type": "text", "text": task_text}]

        # 优先使用指定的图片，否则从文件夹取样本
        if image_path:
            try:
                data_url = encode_image_to_data_url(image_path)
                content.append({"type": "image_url", "image_url": {"url": data_url}})
                logger.info(f"[ClarifyAgent] 已嵌入图片: {image_path}")
            except Exception as e:
                logger.warning(f"[ClarifyAgent] 嵌入图片失败: {e}")
        else:
            images = list_images(folder_path, self.config)
            sample_size = min(self.config.CLARIFY_SAMPLE_IMAGES, len(images))
            sample_images = random.sample(images, sample_size)
            if sample_images:
                logger.info(f"[ClarifyAgent] 共 {len(images)} 张图片，嵌入前 {len(sample_images)} 张样本")
                for img_path in sample_images:
                    try:
                        data_url = encode_image_to_data_url(img_path)
                        content.append({"type": "image_url", "image_url": {"url": data_url}})
                    except Exception as e:
                        logger.warning(f"[ClarifyAgent] 嵌入样本图片失败 {img_path}: {e}")

        self.run(content)

        requirement = self.tool_handler.get_clarified_requirement()
        if requirement is None:
            logger.warning("[ClarifyAgent] 未能完成需求澄清，返回原始需求")
            if isinstance(default_requirement, str):
                requirement = {"_query": default_requirement}
            else:
                requirement = default_requirement

        return requirement
