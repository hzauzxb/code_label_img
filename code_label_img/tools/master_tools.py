"""MasterAgent工具集 - 编排调度工具（子Agent调用、finish）"""

import json
import logging
import os
import threading
from typing import Optional, Callable

from code_label_img.config import Config
from code_label_img.utils import (
    load_default_requirements,
    image_to_label_path,
    image_to_vis_path,
    image_to_requires_path,
    draw_label_visualization,
)

logger = logging.getLogger(__name__)

# 全局需求澄清锁：并行模式下多个图片可能同时需要澄清，串行化避免 input() 交错
_clarify_lock = threading.Lock()
# 澄清进行中标志：用于日志过滤器 + 进度条暂停
_clarify_in_progress = False
# 当前正在做需求澄清的线程 id（澄清未进行时为 None）。
# 被 _OtherThreadLogFilter 用来在澄清期间抑制非澄清线程的日志。
_clarify_thread_id: Optional[int] = None
# 澄清进入/退出钩子：cli.py 注册，用于暂停/恢复进度条等输出
_on_clarify_enter: Optional[Callable] = None
_on_clarify_exit: Optional[Callable] = None


class _OtherThreadLogFilter(logging.Filter):
    """澄清进行时，抑制非澄清线程的日志，避免干扰用户交互。

    - 澄清未进行（_clarify_thread_id is None）：所有日志放行。
    - 澄清进行中：只放行澄清所在线程的日志，其他线程一律 drop（含 INFO/WARNING/ERROR）。

    通过装到 root logger 的 handler 上生效，不修改根 logger 的 level，
    避免"全局静默"副作用（参考历史坑：paddle / setLevel(WARNING)）。
    """

    def filter(self, record: logging.LogRecord) -> bool:
        cur_tid = _clarify_thread_id
        if cur_tid is None:
            return True
        return threading.get_ident() == cur_tid


_clarify_log_filter: Optional[_OtherThreadLogFilter] = None


def install_clarify_log_filter():
    """把"澄清期间抑制其他线程日志"的 Filter 装到 root logger 的所有 handler 上。

    应由 CLI 在初始化 logging 之后调用一次（幂等）。
    """
    global _clarify_log_filter
    if _clarify_log_filter is None:
        _clarify_log_filter = _OtherThreadLogFilter()
    root = logging.getLogger()
    for h in root.handlers:
        if _clarify_log_filter not in h.filters:
            h.addFilter(_clarify_log_filter)


def register_clarify_hooks(on_enter: Optional[Callable] = None, on_exit: Optional[Callable] = None):
    """注册需求澄清的进入/退出钩子（由 cli.py 调用，用于暂停/恢复进度条）"""
    global _on_clarify_enter, _on_clarify_exit
    _on_clarify_enter = on_enter
    _on_clarify_exit = on_exit


def get_master_tools_schema(include_clarify: bool = True) -> list[dict]:
    """返回MasterAgent的工具schema列表（不包含 OCR，OCR 由代码直接调用）"""
    tools = [
        {
            "type": "function",
            "function": {
                "name": "call_coder_agent",
                "description": "调用CoderAgent编写代码分析图片并生成标注。OCR 结果由系统自动注入（结构化 list），无需手动传 ocr_text。如果之前验证未通过，务必将验证反馈通过 validation_feedback 参数传入。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "image_path": {
                            "type": "string",
                            "description": "图片文件路径",
                        },
                        "requirement": {
                            "type": "string",
                            "description": "标注需求的JSON字符串",
                        },
                        "validation_feedback": {
                            "type": "string",
                            "description": "上一次验证未通过时的反馈信息。从 call_validate_agent 返回结果中的 field_results 字段整理获取。仅在重试时提供。",
                        },
                    },
                    "required": ["image_path", "requirement"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "call_validate_agent",
                "description": "调用 ValidateAgent 验证标注的视觉正确性（对比原图与标注可视化图）。验证通过后才能使用finish工具写入标注。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "image_path": {
                            "type": "string",
                            "description": "图片文件路径",
                        },
                        "requirement": {
                            "type": "string",
                            "description": "标注需求的JSON字符串",
                        },
                    },
                    "required": ["image_path", "requirement"],
                },
            },
        },
    ]

    if include_clarify:
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": "call_clarify_agent",
                    "description": "当需要针对特定图片进行额外需求澄清时调用。例如标注验证不通过且需要理解更多需求细节。",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "需要澄清的问题描述",
                            },
                            "image_path": {
                                "type": "string",
                                "description": "相关图片的路径",
                            },
                        },
                        "required": ["query", "image_path"],
                    },
                },
            }
        )

    tools.extend([
        {
            "type": "function",
            "function": {
                "name": "read_default_requirements",
                "description": "读取文件夹中的默认标注需求（default_requirements.json）。",
                "parameters": {
                    "type": "object",
                    "properties": {},
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "finish",
                "description": "写入标注文件并结束任务。只有在call_validate_agent验证通过后才能调用此工具！如果未通过验证，finish会被拒绝。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "image_path": {
                            "type": "string",
                            "description": "图片文件路径，标注将写入同名的.json文件",
                        }
                    },
                    "required": ["image_path"],
                },
            },
        },
    ])

    return tools


class MasterToolHandler:
    """MasterAgent的工具执行处理器

    管理_validation_state状态机，确保验证通过后才能写入标注
    """

    def __init__(
        self,
        llm_client=None,
        config: Optional[Config] = None,
        coder_agent=None,
        validate_agent=None,
        clarify_agent=None,
        process_logger=None,
        folder_path: str = "",
        ask_user_callback: Optional[Callable] = None,
    ):
        self.config = config or Config()
        self.llm = llm_client
        self.coder_agent = coder_agent
        self.validate_agent = validate_agent
        self.clarify_agent = clarify_agent
        self.process_logger = process_logger
        self.folder_path = folder_path
        self.ask_user_callback = ask_user_callback

        # 验证-写入状态机
        self._validation_state = {
            "validated": False,
            "format_validated": False,
            "current_labels": None,
            "validation_id": None,
        }

        # 可视化路径
        self._ocr_vis_path = None
        self._vis_path = None

        # 结构化 OCR 结果（list of dict），由 MasterAgent.process_image() 在执行前设置。
        # 用于绕过 LLM 中转：_tool_call_coder_agent 直接使用此 list 而非 LLM 传入的 ocr_text 字符串，
        # 避免 LLM 复制 JSON 时把 dict 元素退化为字符串。
        self._ocr_result: Optional[list] = None

        # 权威标注需求（从 default_requirements.json 加载），
        # 用于格式校验时作为可信参照，不受 LLM 传入参数影响
        self._canonical_requirement: dict = load_default_requirements(folder_path)

    def set_ocr_result(self, ocr_result: Optional[list]):
        """由 MasterAgent 注入当前图片的结构化 OCR 结果（list of dict）"""
        self._ocr_result = ocr_result

    def handle(self, tool_name: str, args: dict) -> str:
        """处理工具调用"""
        handler_map = {
            "call_coder_agent": self._tool_call_coder_agent,
            "call_validate_agent": self._tool_call_validate_agent,
            "call_clarify_agent": self._tool_call_clarify_agent,
            "read_default_requirements": self._tool_read_default_requirements,
            "finish": self._tool_finish,
        }

        handler = handler_map.get(tool_name)
        if handler is None:
            return json.dumps({"error": f"未知工具 '{tool_name}'"}, ensure_ascii=False)

        return handler(args)

    def _tool_call_coder_agent(self, args: dict) -> str:
        """调用CoderAgent（MasterAgent 自行传入验证反馈）

        OCR 结果使用 self._ocr_result（结构化 list，由 MasterAgent 直接注入），
        忽略 LLM 通过 ocr_text 复制传入的字符串，避免 dict 元素被 LLM 退化为字符串。
        ocr_text 参数仅用于回退（极少触发）。
        """
        image_path = args.get("image_path", "")
        requirement_str = args.get("requirement", "{}")
        validation_feedback = args.get("validation_feedback", "")

        # 优先使用 MasterAgent 注入的结构化 list；缺失时回退解析 LLM 传入的 ocr_text
        ocr_result = self._ocr_result
        if ocr_result is None:
            fallback_text = args.get("ocr_text", "")
            if fallback_text:
                try:
                    ocr_result = json.loads(fallback_text)
                    logger.warning("[MasterAgent] 未注入结构化 OCR，使用 LLM 传入的 ocr_text 解析")
                except json.JSONDecodeError:
                    logger.warning("[MasterAgent] LLM 传入 ocr_text 不是合法 JSON，使用空 OCR")
                    ocr_result = []
            else:
                ocr_result = []

        try:
            requirement = json.loads(requirement_str) if isinstance(requirement_str, str) else requirement_str
        except json.JSONDecodeError:
            return json.dumps({"error": "需求JSON格式不正确"}, ensure_ascii=False)

        if self.coder_agent is None:
            return json.dumps({"error": "CoderAgent未初始化"}, ensure_ascii=False)

        # 验证反馈：直接传给 label()，由 _init_messages 注入到 prompt
        result = self.coder_agent.label(image_path, requirement, ocr_result=ocr_result, validation_feedback=validation_feedback)

        # CoderAgent生成新标注后，重置验证状态
        self._on_coder_result(result)

        # 校验标注格式：key 必须是 requirement 的子集，每个 key 必须有 value(str) 和 bbox(4个数字)
        if "labels" in result:
            passed, errors = self._validate_label_format(result["labels"], requirement)
            if not passed:
                error_lines = ["标注格式校验不通过:"]
                error_lines.extend(f"  - {e}" for e in errors)
                error_msg = "\n".join(error_lines)
                logger.warning(f"[MasterAgent] {error_msg}")
                self._validation_state["format_validated"] = False
                self._validation_state["current_labels"] = None
                return json.dumps({
                    "error": error_msg,
                    "labels": result["labels"],
                    "retryable": True,
                }, ensure_ascii=False)
            self._validation_state["format_validated"] = True
        else:
            self._validation_state["format_validated"] = False

        # 生成标注可视化
        if "labels" in result:
            try:
                vis_path = image_to_vis_path(image_path)
                # 从 requirement dict 的 key 顺序获取字段顺序，用于序号标注
                field_order = list(requirement.keys()) if isinstance(requirement, dict) else None
                draw_label_visualization(image_path, result["labels"], vis_path, field_order=field_order)
                self._vis_path = vis_path
                logger.info(f"[MasterAgent] 标注可视化已保存: {vis_path}")
            except Exception as e:
                logger.warning(f"[MasterAgent] 标注可视化生成失败: {e}")

        # 记录日志（含完整 code，用于调试追溯）
        if self.process_logger:
            self.process_logger.log_tool_call("call_coder_agent", {
                "image_path": image_path,
                "requirement": requirement_str[:200],
                "ocr_blocks": len(ocr_result) if isinstance(ocr_result, list) else 0,
                "content": result.get("content", ""),
                "thinking": result.get("thinking", ""),
            }, result)

        # 返回给 MasterAgent LLM 的观察结果：去掉 code/content/thinking，只保留执行结果和 labels
        observation = {k: v for k, v in result.items() if k not in ("code", "content", "thinking")}
        return json.dumps(observation, ensure_ascii=False)

    def _tool_call_validate_agent(self, args: dict) -> str:
        """调用 ValidateAgent 进行视觉验证"""
        image_path = args.get("image_path", "")
        requirement_str = args.get("requirement", "{}")

        # 格式校验未通过，禁止调用 ValidateAgent
        if not self._validation_state.get("format_validated", False):
            return json.dumps({
                "error": "标注格式校验未通过，无法进行视觉验证。请先调用 call_coder_agent 生成格式正确的标注",
                "passed": False,
            }, ensure_ascii=False)

        try:
            requirement = json.loads(requirement_str) if isinstance(requirement_str, str) else requirement_str
        except json.JSONDecodeError:
            return json.dumps({"error": "需求JSON格式不正确"}, ensure_ascii=False)

        if self.validate_agent is None:
            return json.dumps({"error": "ValidateAgent 未初始化"}, ensure_ascii=False)

        # 确定用于视觉验证的图片（标注可视化图）
        vis_path = self._vis_path if self._vis_path and os.path.exists(self._vis_path) else None

        if not vis_path:
            logger.warning(f"[MasterAgent] 标注可视化图不存在，无法进行视觉验证: image_path={image_path}")
            result = {
                "field_results": {},
                "passed": False,
                "labels": self._validation_state.get("current_labels"),
                "round_id": "",
            }
        else:
            visual_result = self.validate_agent.validate(
                image_path, vis_path, requirement,
                labels=self._validation_state.get("current_labels"),
            )
            visual_passed = visual_result.get("passed", False)
            logger.info(
                f"[MasterAgent] 视觉验证: {'通过' if visual_passed else '未通过'}"
            )
            result = {
                "field_results": visual_result.get("field_results", {}),
                "passed": visual_passed,
                "labels": self._validation_state.get("current_labels"),
                "round_id": visual_result.get("round_id", ""),
                "content": visual_result.get("content", ""),
                "thinking": visual_result.get("thinking", ""),
            }

        # 更新验证状态
        self._handle_validate_result(result)

        # 记录日志
        if self.process_logger:
            self.process_logger.log_tool_call("call_validate_agent", {
                "image_path": image_path,
                "vis_path": vis_path or "(可视化图不存在)",
                "requirement": requirement_str,
                "content": result.get("content", ""),
                "thinking": result.get("thinking", ""),
            }, result)

        return json.dumps(result, ensure_ascii=False)

    def _tool_call_clarify_agent(self, args: dict) -> str:
        """调用ClarifyAgent进行额外澄清（全局串行化：同时只有一张图片在做需求澄清）"""
        global _clarify_in_progress, _clarify_thread_id
        query = args.get("query", "")
        image_path = args.get("image_path", "")

        with _clarify_lock:
            # 暂停进度条
            _clarify_in_progress = True
            # 记录澄清线程 id：日志 Filter 据此抑制其他线程的日志，避免干扰交互
            _clarify_thread_id = threading.get_ident()
            if _on_clarify_enter:
                _on_clarify_enter()

            try:
                # 打印图片路径头，方便用户决策
                print(f"\n{'#'*60}")
                print(f"# 需求澄清")
                print(f"# 图片: {image_path}")
                print(f"# 问题: {query}")
                print(f"{'#'*60}")

                if self.clarify_agent is None:
                    if self.ask_user_callback:
                        answer = self.ask_user_callback(query)
                        result = {"clarified": True, "answer": answer}
                    else:
                        return json.dumps({"error": "ClarifyAgent未初始化且无用户交互回调"}, ensure_ascii=False)
                else:
                    self.clarify_agent.reset()
                    clarified_req = self.clarify_agent.clarify(query, self.folder_path, image_path=image_path)
                    result = {"clarified": True, "requirement": clarified_req}

                    if image_path:
                        try:
                            requires_path = image_to_requires_path(image_path)
                            with open(requires_path, "w", encoding="utf-8") as f:
                                json.dump(clarified_req, f, ensure_ascii=False, indent=2)
                            logger.info(f"[已保存] 图片额外需求: {requires_path}")
                        except Exception as e:
                            logger.warning(f"[警告] 保存图片额外需求失败: {e}")

                # 记录日志（ProcessLogger 写文件，不受日志级别影响）
                if self.process_logger:
                    self.process_logger.log_tool_call("call_clarify_agent", {
                        "query": query,
                        "image_path": image_path,
                    }, result)

            finally:
                _clarify_in_progress = False
                _clarify_thread_id = None
                if _on_clarify_exit:
                    _on_clarify_exit()

        return json.dumps(result, ensure_ascii=False)

    def _tool_read_default_requirements(self, args: dict) -> str:
        """读取默认需求（同时更新内部 canonical requirement 缓存）"""
        requirement = load_default_requirements(self.folder_path)
        if not requirement:
            return json.dumps({"error": f"未找到default_requirements.json in {self.folder_path}"}, ensure_ascii=False)
        # 同步更新权威需求缓存（用于后续格式校验时的可信参照）
        self._canonical_requirement = requirement
        return json.dumps(requirement, ensure_ascii=False)

    def _tool_finish(self, args: dict) -> str:
        """
        finish工具 - 唯一写标注入口

        代码级安全保证：只有验证通过后才能写入标注文件
        """
        image_path = args.get("image_path", "")

        # 安全检查1：验证是否通过
        if not self._validation_state["validated"]:
            error_result = {
                "error": "标注未通过验证，不能写入！请先调用 call_validate_agent 确保验证通过。"
            }
            if self.process_logger:
                self.process_logger.log_error("尝试在未验证通过时写入标注")
            return json.dumps(error_result, ensure_ascii=False)

        # 安全检查2：是否有可写入的标注
        if self._validation_state["current_labels"] is None:
            error_result = {
                "error": "没有可写入的标注结果！请先调用 call_coder_agent 生成标注。"
            }
            return json.dumps(error_result, ensure_ascii=False)

        # 写入标注文件，顶层包裹 is_valid
        label_path = image_to_label_path(image_path)
        labels = self._validation_state["current_labels"]

        # 安全检查3：最终格式校验（以 canonical requirement 为参照，防止 LLM 绕过校验）
        passed, errors = self._validate_label_format(labels)
        if not passed:
            error_lines = ["标注格式校验不通过，拒绝写入:"]
            error_lines.extend(f"  - {e}" for e in errors)
            error_msg = "\n".join(error_lines)
            logger.warning(f"[MasterAgent] finish被拒绝: {error_msg}")
            if self.process_logger:
                self.process_logger.log_error(f"finish被拒绝: {error_msg}")
            return json.dumps({"error": error_msg}, ensure_ascii=False)

        output = {"is_valid": True}
        output.update(labels)

        with open(label_path, "w", encoding="utf-8") as f:
            json.dump(output, f, ensure_ascii=False, indent=2)

        # 写入后重置状态，防止重复写入
        vis_path = self._vis_path
        ocr_vis_path = self._ocr_vis_path
        self._validation_state = {
            "validated": False,
            "format_validated": False,
            "current_labels": None,
            "validation_id": None,
        }
        self._vis_path = None
        self._ocr_vis_path = None

        # 记录日志
        if self.process_logger:
            self.process_logger.log_finish(label_path, vis_path=vis_path, ocr_vis_path=ocr_vis_path)

        return json.dumps({
            "success": True,
            "label_path": label_path,
            "vis_path": vis_path,
            "ocr_vis_path": ocr_vis_path,
        }, ensure_ascii=False)

    def _handle_validate_result(self, result: dict):
        """ValidateAgent 返回结果时的回调 - 更新验证状态"""
        if result.get("passed", False):
            self._validation_state["validated"] = True
            self._validation_state["validation_id"] = result.get("round_id")
        else:
            self._validation_state["validated"] = False

    def _on_coder_result(self, result: dict):
        """CoderAgent返回新标注时 - 重置验证状态"""
        # 新标注生成后，之前的验证结果失效
        self._validation_state["validated"] = False
        self._validation_state["format_validated"] = False
        if "labels" in result:
            self._validation_state["current_labels"] = result["labels"]

    def _validate_label_format(self, labels: dict, requirement: dict = None) -> tuple:
        """校验 labels 格式是否符合要求
        
        规则：
        1. labels 的 key 必须是且只能是 canonical requirement（权威需求）key 的子集
        2. 每个 label 必须是 dict，包含 value（str）和 bbox（4 个数字的 list）
        3. bbox 之间不能有 overlap（相交区域）
        
        Args:
            labels: 待校验的标注 dict
            requirement: 保留参数（向后兼容），实际校验使用 self._canonical_requirement
        
        Returns:
            (passed: bool, errors: list[str])
        """
        # 始终使用权威 canonical requirement 做 key 校验，不受 LLM 传入参数影响
        canonical = self._canonical_requirement
        if not canonical:
            # 防御：若无 canonical requirement（极端情况），回退到参数
            canonical = requirement or {}
        
        errors = []
        req_keys = set(canonical.keys())
        label_keys = set(labels.keys())
        
        # 校验 key 子集
        extra_keys = label_keys - req_keys
        if extra_keys:
            errors.append(
                f"labels 包含不在需求中的字段: {sorted(extra_keys)}，"
                f"需求字段为: {sorted(req_keys)}"
            )
        
        # 校验每个 label 的结构
        for key in sorted(label_keys):
            label = labels.get(key)
            if not isinstance(label, dict):
                errors.append(
                    f"字段 '{key}' 的值必须是 dict（含 value 和 bbox），"
                    f"当前类型: {type(label).__name__}"
                )
                continue
            
            # 校验 value
            if "value" not in label:
                errors.append(f"字段 '{key}' 缺少 'value'")
            elif not isinstance(label["value"], str):
                errors.append(
                    f"字段 '{key}' 的 value 必须是字符串，"
                    f"当前类型: {type(label['value']).__name__}，当前值: {repr(label['value'])}"
                )
            
            # 校验 bbox
            if "bbox" not in label:
                errors.append(f"字段 '{key}' 缺少 'bbox'")
            else:
                bbox = label["bbox"]
                if not isinstance(bbox, list):
                    errors.append(
                        f"字段 '{key}' 的 bbox 必须是 list，"
                        f"当前类型: {type(bbox).__name__}"
                    )
                elif len(bbox) != 4:
                    errors.append(
                        f"字段 '{key}' 的 bbox 必须包含4个数字，当前长度: {len(bbox)}"
                    )
                else:
                    for i, v in enumerate(bbox):
                        if not isinstance(v, (int, float)):
                            errors.append(
                                f"字段 '{key}' 的 bbox[{i}] 必须是数字，"
                                f"当前值: {repr(v)} (类型: {type(v).__name__})"
                            )
                            break
        
        # 校验 bbox 之间是否有 overlap（仅在各字段 bbox 均合法时进行）
        if len(errors) == 0 and len(label_keys) >= 2:
            # 收集所有合法的 bbox
            bbox_map = {}
            for key in sorted(label_keys):
                bbox = labels[key]["bbox"]
                bbox_map[key] = (bbox[0], bbox[1], bbox[2], bbox[3])
            
            # 两两检测 overlap
            keys = sorted(bbox_map.keys())
            overlap_pairs = []
            for i in range(len(keys)):
                a = bbox_map[keys[i]]
                for j in range(i + 1, len(keys)):
                    b = bbox_map[keys[j]]
                    # 标准矩形相交判定：A 与 B 有重叠区域
                    if a[0] < b[2] and a[2] > b[0] and a[1] < b[3] and a[3] > b[1]:
                        # 计算相交区域面积
                        inter_x1 = max(a[0], b[0])
                        inter_y1 = max(a[1], b[1])
                        inter_x2 = min(a[2], b[2])
                        inter_y2 = min(a[3], b[3])
                        inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
                        # 计算各自面积
                        area_a = (a[2] - a[0]) * (a[3] - a[1])
                        area_b = (b[2] - b[0]) * (b[3] - b[1])
                        # 相交区域面积同时小于双方面积的 5% → 视为未重叠
                        if inter_area >= area_a * 0.08 or inter_area >= area_b * 0.08:
                            overlap_pairs.append((keys[i], keys[j]))
            
            if overlap_pairs:
                pair_strs = [f"'{a}' ↔ '{b}'" for a, b in overlap_pairs]
                errors.append(
                    f"存在 bbox 重叠的字段对: {", ".join(pair_strs)}"
                )
        
        return (len(errors) == 0, errors)
