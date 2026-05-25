"""BaseAgent - 实现标准ReAct循环基类

ReAct循环: Thought → Action → Observation
支持function calling的工具调用模式
"""

import json
import logging
from abc import ABC, abstractmethod
from typing import Optional, Union

from openai import APIStatusError

from code_label_img.config import Config
from code_label_img.llm.client import LLMClient
from code_label_img.memory.agent_memory import AgentMemory
from code_label_img.utils import encode_image_to_data_url

logger = logging.getLogger(__name__)


class BaseAgent(ABC):
    """ReAct循环基类

    子类需实现:
    - get_tools(): 返回工具schema列表
    - get_system_prompt(): 返回系统提示
    - get_tool_handler(tool_name): 返回工具执行函数
    """

    def __init__(
        self,
        agent_name: str,
        llm_client: Optional[LLMClient] = None,
        config: Optional[Config] = None,
        max_steps: int = 50,
        image_path: Optional[str] = None,
        enable_thinking: Optional[bool] = None,
    ):
        self.agent_name = agent_name
        self.config = config or Config()
        self.llm = llm_client or LLMClient(self.config)
        self.max_steps = max_steps
        self.image_path = image_path
        self.memory = AgentMemory(agent_name)
        self._finished = False
        self._finish_result = None
        self._failed = False
        self._failure_reason = ""
        # 当前 Agent 的 think 开关（未指定时使用实例默认值，即 Config 中的对应设置）
        self.enable_thinking = enable_thinking

    @abstractmethod
    def get_tools(self) -> list[dict]:
        """返回工具schema列表（OpenAI function calling格式）"""
        pass

    @abstractmethod
    def get_system_prompt(self) -> str:
        """返回系统提示"""
        pass

    @abstractmethod
    def get_tool_handler(self, tool_name: str):
        """返回工具执行函数，接收参数字典，返回结果"""
        pass

    def run(self, task: Union[str, list]) -> str:
        """
        执行ReAct循环主入口

        Args:
            task: 任务描述（字符串）或多模态内容列表 [{"type": "text", ...}, {"type": "image_url", ...}]

        Returns:
            最终执行结果
        """
        task_text = task if isinstance(task, str) else "（多模态任务）"
        logger.info(f"[{self.agent_name}] 开始执行任务: {task_text}")

        # 初始化系统提示
        system_prompt = self.get_system_prompt()
        self.memory.add_system_message(system_prompt)

        # 如果有图片，嵌入为多模态消息；如果 task 本身已是多模态列表则直接使用
        if isinstance(task, list):
            self.memory.add_user_message(task)
        elif self.image_path:
            try:
                image_data_url = encode_image_to_data_url(self.image_path)
                self.memory.add_user_message([
                    {"type": "text", "text": task},
                    {"type": "image_url", "image_url": {"url": image_data_url}},
                ])
                logger.info(f"[{self.agent_name}] 已嵌入图片: {self.image_path}")
            except Exception as e:
                logger.warning(f"[{self.agent_name}] 嵌入图片失败，降级为纯文本: {e}")
                self.memory.add_user_message(task)
        else:
            self.memory.add_user_message(task)

        step = 0
        self._failed = False
        self._failure_reason = ""

        try:
            while not self._finished and step < self.max_steps:
                step += 1
                logger.info(f"[{self.agent_name}] ReAct步骤 {step}/{self.max_steps}")

                # Thought: LLM生成思考并决定动作
                thought, action_result = self._think()

                if self._finished:
                    break

                # 如果LLM没有返回工具调用，将思考内容作为观察返回
                if action_result is None:
                    observation = f"未产生有效动作。请使用可用工具完成任务，或使用finish工具结束。"
                    self.memory.add_trajectory_step(
                        thought=thought,
                        action="无工具调用",
                        observation=observation,
                    )
                    self.memory.add_user_message(f"观察: {observation}")
                    continue

                # Action: 执行工具调用
                tool_name = action_result["name"]
                tool_args = action_result["arguments"]
                logger.info(f"[{self.agent_name}] 调用工具: {tool_name}, 参数: {json.dumps(tool_args, ensure_ascii=False)[:200]}")

                observation = self._act(tool_name, tool_args)

                # 记录轨迹
                self.memory.add_trajectory_step(
                    thought=thought,
                    action=f"{tool_name}({json.dumps(tool_args, ensure_ascii=False)[:200]})",
                    observation=str(observation)[:500],
                )

                # Observation: 将结果反馈给LLM
                self._observe(tool_name, observation)

            if not self._finished and not self._failed:
                logger.warning(f"[{self.agent_name}] 达到最大步骤数 {self.max_steps}，任务未完成")
                self._failed = True
                self._failure_reason = f"达到最大步骤数限制 ({self.max_steps})"

        except Exception as e:
            logger.error(f"[{self.agent_name}] 执行过程异常: {e}")
            self._failed = True
            self._failure_reason = f"执行异常: {str(e)}"

        if self._failed:
            self._finish_result = f"标注失败: {self._failure_reason}"

        self.memory.set_summary(self._finish_result or "")
        logger.info(f"[{self.agent_name}] 任务结束: {'失败' if self._failed else '完成'} - {self._finish_result}")
        return self._finish_result or ""

    def _think(self) -> tuple[str, Optional[dict]]:
        """
        Thought阶段: LLM生成思考并决定下一步动作

        Returns:
            (thought_text, action_result)
            thought_text: LLM的思考内容
            action_result: {"name": tool_name, "arguments": args_dict} 或 None
        """
        messages = self.memory.get_messages_for_llm()
        tools = self.get_tools()

        response = self.llm.chat(messages=messages, tools=tools if tools else None, enable_thinking=self.enable_thinking)

        thought = response.get("content", "")
        action_result = None

        # 如果有工具调用，提取第一个
        if "tool_calls" in response and response["tool_calls"]:
            tc = response["tool_calls"][0]
            try:
                args = json.loads(tc["function"]["arguments"]) if isinstance(tc["function"]["arguments"], str) else tc["function"]["arguments"]
            except json.JSONDecodeError:
                args = {}
            action_result = {
                "name": tc["function"]["name"],
                "arguments": args,
            }

        # 记录助手消息（含思考内容）
        self.memory.add_assistant_message(thought)

        return thought, action_result

    def _act(self, tool_name: str, tool_args: dict) -> str:
        """
        Action阶段: 执行工具调用

        Args:
            tool_name: 工具名称
            tool_args: 工具参数

        Returns:
            工具执行结果字符串
        """
        try:
            handler = self.get_tool_handler(tool_name)
            if handler is None:
                return f"错误：未知工具 '{tool_name}'"

            result = handler(tool_args)

            # 检查是否是finish工具
            if tool_name == "finish":
                self._finished = True
                self._finish_result = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)

            return result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)

        except APIStatusError:
            # LLM API 异常（上下文超长等）直接上浮，由 run() 标记失败，不做重试
            raise
        except Exception as e:
            error_msg = f"工具执行错误 [{tool_name}]: {str(e)}"
            logger.error(f"[{self.agent_name}] {error_msg}")
            return error_msg

    def _observe(self, tool_name: str, observation: str):
        """
        Observation阶段: 将工具执行结果反馈给LLM

        Args:
            tool_name: 工具名称
            observation: 执行结果
        """
        # 添加工具结果消息
        self.memory.add_message("tool", observation)
        # 同时以用户消息形式提示LLM继续思考
        self.memory.add_user_message(
            f"工具 {tool_name} 的执行结果:\n{observation}\n\n请继续思考下一步操作。"
        )

    def reset(self):
        """重置Agent状态"""
        self.memory.clear()
        self._finished = False
        self._finish_result = None
        self._failed = False
        self._failure_reason = ""
