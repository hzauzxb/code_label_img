"""Agent独享记忆管理 - 每个Agent有自己的记忆，互不干扰"""

import json
from datetime import datetime
from typing import Union


class AgentMemory:
    """Agent记忆管理器

    每个Agent独享记忆，包含：
    - messages: 对话历史列表
    - trajectory: ReAct轨迹（thought, action, observation）
    - summary: 执行摘要
    """

    def __init__(self, agent_name: str):
        self.agent_name = agent_name
        self.messages: list[dict] = []
        self.trajectory: list[dict] = []
        self.summary: str = ""

    def add_message(self, role: str, content: Union[str, list]):
        """添加一条消息到对话历史，支持纯文本或多模态内容"""
        self.messages.append({
            "role": role,
            "content": content,
            "timestamp": datetime.now().isoformat(),
        })

    def add_system_message(self, content: str):
        """添加系统消息"""
        self.messages.insert(0, {
            "role": "system",
            "content": content,
            "timestamp": datetime.now().isoformat(),
        })

    def add_user_message(self, content: str):
        """添加用户消息"""
        self.add_message("user", content)

    def add_assistant_message(self, content: str):
        """添加助手消息"""
        self.add_message("assistant", content)

    def add_trajectory_step(self, thought: str, action: str, observation: str):
        """添加一条ReAct轨迹步骤"""
        self.trajectory.append({
            "step": len(self.trajectory) + 1,
            "thought": thought,
            "action": action,
            "observation": observation,
            "timestamp": datetime.now().isoformat(),
        })

    def add_agent_call_record(self, agent_name: str, call_time: str, result_summary: str):
        """记录子Agent调用结果（MasterAgent专用）"""
        self.trajectory.append({
            "step": len(self.trajectory) + 1,
            "type": "agent_call",
            "agent_name": agent_name,
            "call_time": call_time,
            "result_summary": result_summary,
            "timestamp": datetime.now().isoformat(),
        })

    def get_messages_for_llm(self) -> list[dict]:
        """获取用于LLM调用的消息列表（去除timestamp）"""
        return [
            {"role": msg["role"], "content": msg["content"]}
            for msg in self.messages
        ]

    def set_summary(self, summary: str):
        """设置执行摘要"""
        self.summary = summary

    def clear(self):
        """清空记忆"""
        self.messages = []
        self.trajectory = []
        self.summary = ""

    def to_dict(self) -> dict:
        """序列化为字典"""
        return {
            "agent_name": self.agent_name,
            "messages": self.messages,
            "trajectory": self.trajectory,
            "summary": self.summary,
        }

    def __repr__(self) -> str:
        return (
            f"AgentMemory(agent={self.agent_name}, "
            f"messages={len(self.messages)}, "
            f"trajectory_steps={len(self.trajectory)})"
        )
