"""MasterAgent - 每张图片的标注编排Agent（ReAct Loop）"""

import json
import logging
import os
from typing import Callable, Optional

from code_label_img.agents.base_agent import BaseAgent
from code_label_img.agents.coder_agent import CoderAgent
from code_label_img.agents.validate_agent import ValidateAgent
from code_label_img.agents.clarify_agent import ClarifyAgent
from code_label_img.config import Config
from code_label_img.llm.client import LLMClient
from code_label_img.logger.process_logger import ProcessLogger
from code_label_img.ocr import PaddleOCREngine
from code_label_img.tools.master_tools import MasterToolHandler, get_master_tools_schema
from code_label_img.utils import (
    image_to_ocr_vis_path,
    image_to_ocr_split_vis_path,
    image_to_ocr_json_path,
    draw_ocr_visualization,
    resize_image_to_max_size,
    # split_gap_lines,  # 暂时禁用间距切分
    split_colon_lines,
    # split_space_lines,  # 暂时禁用空格切分
    split_currency_lines,
    split_language_lines,
    split_bracket_lines,
    strip_chars_from_ocr,
)

logger = logging.getLogger(__name__)

MASTER_SYSTEM_PROMPT_BASE = """你是一个图片标注编排助手（MasterAgent）。你负责协调完成一张图片的信息抽取标注任务。

OCR 已预先执行，结果会附在任务消息中，你无需关心 OCR。

## 输出格式（固定）
标注结果为 JSON，每个 key 必须与标注需求（default_requirements.json）中的字段名完全一致：
```json
{
  "is_valid": true,
  "字段A": {"value": "示例值", "bbox": [10, 20, 200, 60]},
  "字段B": {"value": "2025-01-01", "bbox": [300, 100, 500, 130]},
  "字段C": {"value": "1234.56", "bbox": [400, 200, 550, 230]},
  ...
}
```
- `is_valid` 表示整张图片的标注是否通过了视觉验证，由系统在写入标注时自动添加
- 字段 key 必须使用中文，且与需求中的字段名严格一致
- 如果某个字段在图片中没有对应内容（值为空），**不要输出该字段**
- **bbox 只圈出 `value` 对应的文字区域**，不包含字段名 key（key 由系统可视化时自动叠加到标注框上）

### 换行文字处理规则
- 如果某个字段的 value 在原图中跨多行（换行），应将多行合并为一个标注：
  - **bbox**：取所有行的外接矩形（union）
  - **value**：拼接所有行文字，去掉换行符

可用工具说明：
1. call_coder_agent - 调用代码助手编写代码分析图片并生成标注。系统会自动注入结构化 OCR 结果，无需你传 ocr_text。**重试时**可通过 validation_feedback 传入不通过的反馈信息，系统会自动将上次标注的可视化图（含标注框，不同字段不同颜色）一并提供给 CoderAgent 参考。
2. call_validate_agent - 调用视觉验证助手（ValidateAgent），对比原图与标注可视化图判断标注是否正确。验证通过后才能写入标注。
3. read_default_requirements - 读取默认标注需求。
4. finish - 写入标注文件并结束任务。只有在验证通过后才能调用！

重要规则：
- OCR 结果由系统直接注入 CoderAgent，无需你转发；任务消息中的 OCR 文本概览仅用于你的推理参考
- 标注必须通过视觉验证后才能使用finish写入
- 如果验证不通过，你必须分析原因并重新调用 call_coder_agent，**且必须将验证反馈（根据 field_results 字段整理）通过 validation_feedback 参数传入**
- 每次call_coder_agent生成新标注后，之前的验证结果会失效，需要重新验证

标准流程：
1. 读取默认需求（read_default_requirements）
2. 调用CoderAgent生成标注（call_coder_agent）
3. 调用视觉验证（call_validate_agent）
4. 验证通过后调用finish写入标注

如果验证不通过，根据反馈决定下一步：调整策略、重新标注等。
"""

_MASTER_SYSTEM_PROMPT_WITH_CLARIFY = """
3. call_clarify_agent - 如果需要额外澄清需求，调用澄清助手。
"""

_MASTER_SYSTEM_PROMPT_CLARIFY_RULE = """- 你也可以调用 ClarifyAgent 澄清需求，或调整策略
"""


def _build_master_prompt(include_clarify: bool) -> str:
    """根据是否包含 clarify 工具构建 MasterAgent 系统提示"""
    if not include_clarify:
        return MASTER_SYSTEM_PROMPT_BASE

    # 在工具列表和规则中插入 clarify 相关内容
    prompt = MASTER_SYSTEM_PROMPT_BASE
    # 在 "3. read_default_requirements" 之前插入 clarify 工具
    prompt = prompt.replace(
        "3. read_default_requirements",
        "3. call_clarify_agent - 如果需要额外澄清需求，调用澄清助手。\n4. read_default_requirements",
    )
    # 更新后续编号（4. finish → 5. finish）
    prompt = prompt.replace("4. finish", "5. finish")
    # 插入 clarify 规则
    prompt = prompt.replace(
        "如果验证不通过，根据反馈决定下一步：调整策略、重新标注等。",
        "如果验证不通过，根据反馈决定下一步：修改需求、重新标注等。\n- 你也可以调用 ClarifyAgent 澄清需求，或调整策略",
    )
    return prompt


# 保留旧的 MASTER_SYSTEM_PROMPT 常量以兼容（半自动模式默认使用）
MASTER_SYSTEM_PROMPT = _build_master_prompt(include_clarify=True)


class MasterAgent(BaseAgent):
    """标注编排Agent - ReAct Loop

    每张图片启动一个独立实例，自主决策调用哪些工具和Agent。
    通过_validation_state状态机从代码层面保证：
    只有ValidateAgent验证通过后，finish工具才能写入标注文件。
    """

    def __init__(
        self,
        image_path: str,
        folder_path: str,
        llm_client: Optional[LLMClient] = None,
        config: Optional[Config] = None,
        ask_user_callback: Optional[Callable] = None,
        enable_master_clarify: bool = True,
    ):
        super().__init__(
            agent_name=f"MasterAgent-{id(self)}",
            llm_client=llm_client,
            config=config,
            max_steps=config.MASTER_MAX_STEPS if config else 50,
            image_path=image_path,
            enable_thinking=config.MASTER_ENABLE_THINKING if config else None,
        )
        self.image_path = image_path
        self.folder_path = folder_path
        self.ask_user_callback = ask_user_callback
        self._enable_master_clarify = enable_master_clarify

        # 初始化子Agent（共享同一个LLM客户端）
        self.coder_agent = CoderAgent(self.llm, self.config, enable_thinking=self.config.CODER_ENABLE_THINKING)
        self.validate_agent = ValidateAgent(self.llm, self.config, enable_thinking=self.config.VALIDATE_ENABLE_THINKING)
        self.clarify_agent = ClarifyAgent(self.llm, self.config, ask_user_callback)

        # 初始化过程日志记录器
        self.process_logger = ProcessLogger(image_path, folder_path, self.config)

        # 初始化工具处理器
        self.tool_handler = MasterToolHandler(
            llm_client=self.llm,
            config=self.config,
            coder_agent=self.coder_agent,
            validate_agent=self.validate_agent,
            clarify_agent=self.clarify_agent,
            process_logger=self.process_logger,
            folder_path=folder_path,
            ask_user_callback=ask_user_callback,
        )

    def get_tools(self) -> list[dict]:
        return get_master_tools_schema(include_clarify=self._enable_master_clarify)

    def get_system_prompt(self) -> str:
        return _build_master_prompt(include_clarify=self._enable_master_clarify)

    def get_tool_handler(self, tool_name: str):
        def handler(args):
            result = self.tool_handler.handle(tool_name, args)

            # 特殊处理: finish工具设置完成标记
            if tool_name == "finish":
                try:
                    parsed = json.loads(result) if isinstance(result, str) else result
                    if parsed.get("success"):
                        self._finished = True
                        self._finish_result = result
                except (json.JSONDecodeError, AttributeError):
                    pass

            return result
        return handler

    def process_image(self, ocr_result: list = None) -> str:
        """处理单张图片的标注

        每张图片独立：重置所有子Agent状态，不携带任何历史记忆。
        唯一共享的是 default_requirements.json 文件内容。
        OCR 在此直接执行（不通过工具），结果注入任务消息。
        处理结束时统一清理 tmp/ 中该图片的代码文件。

        Args:
            ocr_result: 预计算的 OCR 结果 list。为 None 时内部执行 OCR。
        """
        # 新图片：重置所有子Agent状态（CoderAgent 有状态化消息，ClarifyAgent 有 BaseAgent 记忆）
        self.coder_agent.reset()
        self.clarify_agent.reset()

        try:
            # 1. OCR（如已预计算则跳过；如已有 _ocr.json 缓存则读取）
            if ocr_result is None:
                ocr_json_path = image_to_ocr_json_path(self.image_path)
                if os.path.exists(ocr_json_path):
                    try:
                        with open(ocr_json_path, "r", encoding="utf-8") as f:
                            ocr_result = json.load(f)
                        # 冒号拆分 → 中英文拆分 → 括号拆分（顺序不可变，间距/空格切分暂时禁用）
                        if any(line.get("chars") for line in ocr_result):
                            # ocr_result = split_gap_lines(ocr_result)  # 暂时禁用
                            ocr_result = split_colon_lines(ocr_result)
                            # ocr_result = split_space_lines(ocr_result)  # 暂时禁用
                            ocr_result = split_language_lines(ocr_result)
                            ocr_result = split_bracket_lines(ocr_result)
                        logger.info(
                            f"[MasterAgent] 使用已有 OCR 缓存（{len(ocr_result)} 个文本块）"
                        )
                    except Exception:
                        logger.warning(f"[MasterAgent] OCR 缓存文件损坏，重新识别")
                        ocr_result = None

                if ocr_result is None:
                    ocr_result = []
                    try:
                        ocr_engine = PaddleOCREngine(
                            det_model_dir=self.config.PPOCR_DET_MODEL_DIR,
                            rec_model_dir=self.config.PPOCR_REC_MODEL_DIR,
                            cls_model_dir=self.config.PPOCR_CLS_MODEL_DIR,
                            use_gpu=self.config.PPOCR_USE_GPU,
                            use_cls=self.config.PPOCR_USE_CLS,
                        )
                        # OCR 前统一缩放图片，后续坐标与图片尺寸天然一致
                        resize_image_to_max_size(self.image_path)
                        raw_ocr = ocr_engine.recognize(self.image_path, char_bbox=True)
                        # 保存原始 OCR 结果到 JSON（不切冒号）
                        try:
                            ocr_json_path = image_to_ocr_json_path(self.image_path)
                            with open(ocr_json_path, "w", encoding="utf-8") as f:
                                json.dump(raw_ocr, f, ensure_ascii=False, indent=2)
                            logger.info(f"[MasterAgent] OCR 结果已保存: {ocr_json_path}")
                        except Exception as e:
                            logger.warning(f"[MasterAgent] OCR 结果保存失败: {e}")

                        # OCR 可视化（原始结果）
                        ocr_vis_path = image_to_ocr_vis_path(self.image_path)
                        draw_ocr_visualization(self.image_path, raw_ocr, ocr_vis_path)
                        self.tool_handler._ocr_vis_path = ocr_vis_path
                        logger.info(f"[MasterAgent] OCR 可视化已保存: {ocr_vis_path}")

                        # 冒号拆分 → 货币符号拆分 → 中英文拆分 → 括号拆分（顺序不可变，间距/空格切分暂时禁用）
                        # ocr_result = split_gap_lines(raw_ocr)  # 暂时禁用
                        ocr_result = split_colon_lines(raw_ocr)
                        # ocr_result = split_space_lines(ocr_result)  # 暂时禁用
                        ocr_result = split_currency_lines(ocr_result)
                        ocr_result = split_language_lines(ocr_result)
                        ocr_result = split_bracket_lines(ocr_result)
                        logger.info(f"[MasterAgent] OCR 完成: {len(ocr_result)} 个文本块")

                        # 记录日志
                        self.process_logger.log_tool_call("ocr_image", {"image_path": self.image_path}, ocr_result)
                    except Exception as e:
                        logger.error(f"[MasterAgent] OCR 失败: {e}")
                        self.process_logger.log_tool_call("ocr_image", {"image_path": self.image_path}, {"error": str(e)})

                        # OCR 失败 → 直接走标注失败流程，不继续后续步骤
                        self._failed = True
                        self._failure_reason = f"OCR 识别失败: {str(e)}"
                        self.process_logger.log_failure(self._failure_reason)
                        return f"标注失败: {self._failure_reason}"
            else:
                # 冒号拆分 → 货币符号拆分 → 中英文拆分 → 括号拆分（顺序不可变，间距/空格切分暂时禁用）
                if any(line.get("chars") for line in ocr_result):
                    # ocr_result = split_gap_lines(ocr_result)  # 暂时禁用
                    ocr_result = split_colon_lines(ocr_result)
                    # ocr_result = split_space_lines(ocr_result)  # 暂时禁用
                    ocr_result = split_currency_lines(ocr_result)
                    ocr_result = split_language_lines(ocr_result)
                    ocr_result = split_bracket_lines(ocr_result)
                logger.info(f"[MasterAgent] 使用预计算 OCR 结果（{len(ocr_result)} 个文本块）")

            # 2. 将结构化 OCR 结果直接注入 MasterToolHandler（绕过 LLM 中转）
            #    去掉 chars（逐字级 bbox），仅保留每个文本块的 text+bbox
            ocr_stripped = strip_chars_from_ocr(ocr_result)
            self.tool_handler.set_ocr_result(ocr_stripped)

            # OCR 拆分后可视化（_ocr_split.jpg）
            try:
                ocr_split_vis_path = image_to_ocr_split_vis_path(self.image_path)
                draw_ocr_visualization(self.image_path, ocr_result, ocr_split_vis_path, char_level=False, line_width=2)
                logger.info(f"[MasterAgent] OCR 拆分可视化已保存: {ocr_split_vis_path}")
            except Exception as e:
                logger.warning(f"[MasterAgent] OCR 拆分可视化生成失败: {e}")
            ocr_text = json.dumps(ocr_stripped, ensure_ascii=False) if ocr_stripped else ""
            
            
            task = f"""请为以下图片生成标注：
            
图片路径: {self.image_path}
图片文件夹: {self.folder_path}

OCR 已预先执行（结构化 list 已由系统直接注入 CoderAgent，无需复制 JSON 传递）。
OCR 结果文本概览（供你推理参考）：
{ocr_text}

请按照标准流程操作：读取默认需求 → 调用CoderAgent生成标注 → 验证 → 写入。
注意：调用 call_coder_agent 时无需传 ocr_text 参数，系统会自动注入结构化 OCR。"""

            result = self.run(task)

            if not self._finished:
                if self._failed:
                    self.process_logger.log_failure(self._failure_reason)
                else:
                    self.process_logger.log_error(f"标注未完成: {result}")

            return result
        finally:
            # 无论成功/失败/异常，清理该图片在 tmp 中的代码文件
            try:
                self.coder_agent.tool_handler.cleanup()
            except Exception as e:
                logger.warning(f"[MasterAgent] 清理 tmp 代码文件失败: {e}")
