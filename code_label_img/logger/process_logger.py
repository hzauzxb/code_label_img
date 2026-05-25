"""过程日志记录器 - 每张图片一个Markdown文件记录标注全过程"""

import json
from datetime import datetime
from pathlib import Path

from code_label_img.config import Config


class ProcessLogger:
    """记录每张图片的标注过程到同名Markdown文件"""

    def __init__(self, image_path: str, folder_path: str, config: Config = None):
        self.config = config or Config()
        self.image_path = image_path
        self.folder_path = folder_path
        self.log_path = str(Path(image_path).with_suffix(".md"))
        self.step_count = 0
        self.start_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self._init_log()

    def _init_log(self):
        """初始化日志文件，写入基本信息"""
        image_name = Path(self.image_path).name
        content = f"""# 标注过程日志: {image_name}

## 基本信息
- 图片路径: {self.image_path}
- 开始时间: {self.start_time}

"""
        with open(self.log_path, "w", encoding="utf-8") as f:
            f.write(content)

    def log_tool_call(self, tool_name: str, inputs: dict, result):
        """
        记录一次工具调用

        Args:
            tool_name: 工具名称
            inputs: 工具输入参数
            result: 工具执行结果
        """
        self.step_count += 1
        step_title = f"步骤 {self.step_count}: {tool_name}"

        # 格式化输入
        input_lines = []
        for k, v in inputs.items():
            if isinstance(v, str) and len(v) > 200:
                v = v[:200] + "..."
            input_lines.append(f"- {k}: {v}")

        # 格式化结果
        result_section = ""
        if tool_name == "call_coder_agent" and isinstance(result, dict):
            if "code" in result:
                result_section += f"\n- 生成的代码:\n```python\n{result['code']}\n```\n"
            if "execution_result" in result:
                result_section += f"- 代码执行结果: {result['execution_result']}\n"
            if "labels" in result:
                result_section += f"- 标注结果: {json.dumps(result['labels'], ensure_ascii=False)}\n"
            if result.get("thinking"):
                result_section += f"\n<details>\n<summary>💭 思考过程</summary>\n\n{result['thinking']}\n\n</details>\n"
            if result.get("content"):
                result_section += f"\n<details>\n<summary>📝 LLM 输出</summary>\n\n{result['content']}\n\n</details>\n"
        elif tool_name == "call_validate_agent" and isinstance(result, dict):
            result_section += f"- 验证结果: {'✅ 通过' if result.get('passed') else '❌ 未通过'}\n"
            field_results = result.get("field_results", {})
            if field_results:
                result_section += "- 逐字段验证详情:\n"
                for fname, fr in field_results.items():
                    if isinstance(fr, dict):
                        f_passed = "✅" if fr.get("passed") else "❌"
                        f_issue = fr.get("issue", "")
                        result_section += f"  - {f_passed} **{fname}**: {f_issue}\n"
                    else:
                        result_section += f"  - {fname}: {fr}\n"
            if result.get("thinking"):
                result_section += f"\n<details>\n<summary>💭 思考过程</summary>\n\n{result['thinking']}\n\n</details>\n"
            if result.get("content"):
                result_section += f"\n<details>\n<summary>📝 LLM 输出</summary>\n\n{result['content']}\n\n</details>\n"
        elif tool_name == "ocr_image" and isinstance(result, list):
            block_count = len(result)
            result_section += f"- OCR 文本块数: {block_count}\n"
        else:
            result_str = str(result)
            if len(result_str) > 500:
                result_str = result_str[:500] + "..."
            result_section += f"- 结果: {result_str}\n"

        section = f"""## {step_title}
- 工具: {tool_name}
{chr(10).join(input_lines)}
{result_section}
"""
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(section)

    def log_finish(self, label_path: str, vis_path: str = None, ocr_vis_path: str = None):
        """记录标注完成"""
        end_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        lines = [
            f"## 标注完成",
            f"- 标注文件: {label_path}",
        ]
        if vis_path:
            lines.append(f"- 标注可视化: {vis_path}")
        if ocr_vis_path:
            lines.append(f"- OCR 可视化: {ocr_vis_path}")
        lines.append(f"- 结束时间: {end_time}")
        section = "\n".join(lines) + "\n"
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(section)

    def log_failure(self, reason: str):
        """记录标注失败（不移除已记录的步骤信息）"""
        end_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        section = f"""## 标注失败
- 失败原因: {reason}
- 结束时间: {end_time}

"""
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(section)

    def log_error(self, error_msg: str):
        """记录错误信息"""
        self.step_count += 1
        section = f"""## 步骤 {self.step_count}: 错误
- 错误信息: {error_msg}

"""
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(section)
