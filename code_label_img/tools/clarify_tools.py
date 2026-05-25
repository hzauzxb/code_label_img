"""ClarifyAgent工具集 - 需求澄清工具"""

import json
from typing import Callable, Optional


def get_clarify_tools_schema() -> list[dict]:
    """返回ClarifyAgent的工具schema列表"""
    return [
        {
            "type": "function",
            "function": {
                "name": "ask_user",
                "description": "向用户提问以澄清需求。当需求中有模糊或不确定的地方时使用。应尽可能提供选项供用户选择，用户也可以提供自定义回答。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "question": {
                            "type": "string",
                            "description": "向用户提出的问题",
                        },
                        "options": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "可选的答案选项列表，最多5个。例如：[\"仅提取标题\", \"提取全部文字\", \"提取指定区域的文字\"]。用户可以选择其中一个选项，也可以输入自定义回答。若超过5个选项，工具将报错并要求重新生成问题。",
                        },
                    },
                    "required": ["question"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "finish_clarification",
                "description": "结束需求澄清，输出结构化的需求JSON。当所有模糊点都已澄清后调用。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "requirement_json": {
                            "type": "string",
                            "description": "结构化的需求JSON字符串，格式为扁平字典：{\"字段名\": \"标注要求描述\", ...}，key 为字段中文名，value 为该字段的标注要求"
                        }
                    },
                    "required": ["requirement_json"],
                },
            },
        },
    ]


class ClarifyToolHandler:
    """ClarifyAgent的工具执行处理器"""

    def __init__(self, ask_user_callback: Optional[Callable] = None):
        self.ask_user_callback = ask_user_callback or self._default_ask_user
        self._clarified_requirement = None
        self._locked_fields: Optional[list] = None  # 字段锁定模式下的固定字段列表

    def set_field_lock(self, fields: Optional[list]):
        """设置字段锁定模式。传入字段名列表，None 表示解除锁定。"""
        self._locked_fields = fields

    def _default_ask_user(self, question: str, options: list = None) -> str:
        """默认的用户交互方式 - 控制台输入，支持选项选择或自定义回答"""
        options = options or []
        print(f"\n{'='*60}")
        print(f"[ClarifyAgent 提问]: {question}")
        if options:
            print(f"\n可选答案:")
            for i, opt in enumerate(options, 1):
                print(f"  [{i}] {opt}")
            print(f"  [0] 自定义回答（输入你的答案）")
            print()
            while True:
                choice = input(f"请输入选项编号 (1-{len(options)}) 或 0 自定义回答: ").strip()
                if choice == "0":
                    answer = input("请输入你的自定义回答: ").strip()
                    if answer:
                        return answer
                    print("回答不能为空，请重新输入。")
                else:
                    try:
                        idx = int(choice)
                        if 1 <= idx <= len(options):
                            return options[idx - 1]
                        else:
                            print(f"请输入 1-{len(options)} 之间的数字，或 0 自定义回答。")
                    except ValueError:
                        print(f"无效输入，请输入数字选项。")
        else:
            answer = input("[你的回答]: ").strip()
            while not answer:
                print("回答不能为空，请重新输入。")
                answer = input("[你的回答]: ").strip()
            return answer

    def handle(self, tool_name: str, args: dict) -> str:
        """处理工具调用"""
        if tool_name == "ask_user":
            return self._tool_ask_user(args)
        elif tool_name == "finish_clarification":
            return self._tool_finish_clarification(args)
        else:
            return f"错误：未知工具 '{tool_name}'"

    def _tool_ask_user(self, args: dict) -> str:
        """向用户提问"""
        question = args.get("question", "")
        options = args.get("options", [])
        if len(options) > 5:
            return f"错误：选项数量不能超过5个（当前提供了 {len(options)} 个）。请精简选项后重新生成问题，最多保留5个最相关的选项。"
        answer = self.ask_user_callback(question, options)
        return f"用户回答: {answer}"

    def _tool_finish_clarification(self, args: dict) -> str:
        """结束澄清，输出需求JSON"""
        requirement_str = args.get("requirement_json", "{}")
        try:
            requirement = json.loads(requirement_str) if isinstance(requirement_str, str) else requirement_str
        except json.JSONDecodeError:
            return "错误：需求JSON格式不正确，请重新生成"

        # 校验：必须是非空 dict，且所有 key/value 为字符串
        if not isinstance(requirement, dict) or len(requirement) == 0:
            return "错误：需求JSON必须是非空字典"
        for k, v in requirement.items():
            if not isinstance(k, str) or not isinstance(v, str):
                return f"错误：字段 '{k}' 的 key 和 value 必须都是字符串"

        # 字段锁定校验
        if self._locked_fields is not None:
            input_keys = set(requirement.keys())
            locked_keys = set(self._locked_fields)
            extra = input_keys - locked_keys
            missing = locked_keys - input_keys
            if extra or missing:
                msgs = []
                if extra:
                    msgs.append(f"增加了字段: {sorted(extra)}")
                if missing:
                    msgs.append(f"缺少了字段: {sorted(missing)}")
                return f"错误：字段已被锁定，只能修改已有字段的描述，不能增删字段。{'；'.join(msgs)}"

        self._clarified_requirement = requirement
        return json.dumps(requirement, ensure_ascii=False, indent=2)

    def get_clarified_requirement(self) -> dict:
        """获取澄清后的需求"""
        return self._clarified_requirement
