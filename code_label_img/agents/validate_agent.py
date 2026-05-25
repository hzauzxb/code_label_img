"""ValidateAgent - 使用多模态LLM验证标注的视觉正确性"""

import json
import logging
import re
import uuid
from typing import Optional

from code_label_img.config import Config
from code_label_img.llm.client import LLMClient

logger = logging.getLogger(__name__)

VALIDATE_SYSTEM_PROMPT = """你是一个标注视觉验证助手（ValidateAgent）。你的任务是**从视觉维度**验证图片标注结果是否正确。

你只能看到两张图片：原图 和 标注可视化图（在原图上叠加了不同颜色的标注框和字段标签，不同字段使用不同颜色以便区分），以及标注需求文本。

**重要：可视化图上的白色文字为系统叠加的标注标签，不是原图内容，请勿将其误判为原图文字。**

## 你的职责
- 仔细观察原图和标注可视化图
- 对照标注需求，逐字段检查是否全部标注，如果任意一个字段验证不通过，整体 `passed` 必须为 `false`
- **bbox是否准确**：bbox是否准确覆盖了需抽取字段Value的文字区域。
- **检查是否有漏标**：如果某个字段在原图中确实有对应的文字内容，标注结果中却未标注该字段，这是漏标，必须判定为不通过
- **空值字段规则**：如果某个字段在原图中**确实没有任何对应的文字内容**，标注结果中不出现该字段是正确的，不应判定为"漏标"


你必须在回复中给出以下JSON格式的验证结果：
{
  "field_results": {
    "字段名": {"issue": "该字段的具体问题（通过时为列出检查的项目）", "passed": true/false},
    ...
  },
  "passed": true/false,
}
- `field_results` 必须包含标注需求中的**每一个字段**（无论是否标注，均需给出验证结论）
- issue中有两个检查项，即bbox是否准确、是否有漏标。检查通过则该字段passed为true， 否则为false
- 任意一个字段 `passed` 为 false，整体 `passed` 必须为 false
"""


class ValidateAgent:
    """标注视觉验证Agent - 非ReAct，单次多模态调用"""

    def __init__(
        self,
        llm_client: Optional[LLMClient] = None,
        config: Optional[Config] = None,
        enable_thinking: Optional[bool] = None,
    ):
        self.config = config or Config()
        self.llm = llm_client or LLMClient(self.config)
        # 当前 Agent 的 think 开关（未指定时回退到 Config 的 VALIDATE_ENABLE_THINKING）
        self.enable_thinking = enable_thinking if enable_thinking is not None else self.config.VALIDATE_ENABLE_THINKING

    def validate(
        self, image_path: str, vis_path: str, requirement: dict,
        labels: Optional[dict] = None,
    ) -> dict:
        """视觉验证标注结果，返回 {field_results, passed, round_id}

        Args:
            image_path: 原始图片路径
            vis_path: 标注可视化图路径（叠加了标注框）
            requirement: 标注需求字典
            labels: 当前标注结果字典（用于告知 LLM 哪些字段已标注/未标注）

        Returns:
            验证结果字典，包含 field_results（逐字段验证详情）、passed、round_id
        """
        round_id = str(uuid.uuid4())[:8]

        requirement_str = json.dumps(requirement, ensure_ascii=False, indent=2)
        requirement_keys = list(requirement.keys())

        prompt = f"""请从视觉维度逐字段验证以下图片的标注结果：
标注需求:
{requirement_str}
请综合视觉观察给出验证结论。回复必须是JSON格式。"""

        # 生成字段标注状态文本（追加到可视化图之后）
        after_images_text = self._build_field_status_text(requirement_keys, labels)

        try:
            response = self.llm.chat_with_images(
                text=prompt,
                image_paths=[image_path, vis_path],
                system_prompt=VALIDATE_SYSTEM_PROMPT,
                enable_thinking=self.enable_thinking,
                image_labels=["原图", "标注可视化图"],
                after_images_text=after_images_text,
            )

            content = response.get("content", "")
            thinking = response.get("thinking", "")
            validate_result = self._parse_validate_response(content)

            field_results = validate_result.get("field_results", {})
            passed = validate_result.get("passed", False)

            if passed:
                logger.info(f"[ValidateAgent] 视觉验证通过 (round={round_id})")
            else:
                logger.info(f"[ValidateAgent] 视觉验证未通过 (round={round_id})")

            return {
                "field_results": field_results,
                "passed": passed,
                "round_id": round_id,
                "content": content,
                "thinking": thinking,
            }

        except Exception as e:
            logger.error(f"[ValidateAgent] 验证过程出错: {e}")
            return {
                "field_results": {},
                "passed": False,
                "round_id": round_id,
                "content": "",
                "thinking": "",
            }

    def _build_field_status_text(
        self, requirement_keys: list, labels: Optional[dict]
    ) -> str:
        """生成字段标注状态文本，告知 LLM 哪些字段已标注、哪些未标注"""
        if not labels:
            return ""

        labeled = [k for k in requirement_keys if k in labels]
        unlabeled = [k for k in requirement_keys if k not in labels]

        lines = ["\n**标注字段状态：**"]
        if labeled:
            lines.append(f"- 已标注字段：{', '.join(labeled)}")
        else:
            lines.append("- 已标注字段：（无）")
        if unlabeled:
            lines.append(f"- 未标注字段：{', '.join(unlabeled)}")
            lines.append("注意：未标注字段可能是原图中不存在对应文字（空值字段不应标注），也可能是 CoderAgent 漏标，请结合原图仔细判断。")
        else:
            lines.append("- 未标注字段：（无）")

        return "\n".join(lines)

    def _parse_validate_response(self, content: str) -> dict:
        """从LLM回复中解析验证结果JSON"""
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            pass

        json_pattern = re.compile(r'```(?:json)?\s*([\s\S]*?)```')
        matches = json_pattern.findall(content)
        for match in matches:
            try:
                return json.loads(match.strip())
            except json.JSONDecodeError:
                continue

        brace_pattern = re.compile(r'\{[\s\S]*\}')
        match = brace_pattern.search(content)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass

        logger.warning("[ValidateAgent] 无法解析验证结果JSON")
        return {
            "passed": False,
            "field_results": {},
        }
