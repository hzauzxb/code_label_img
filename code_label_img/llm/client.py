"""LLM客户端 - 封装OpenAI SDK对接自部署Qwen3.5"""

import json
from typing import Optional

from openai import OpenAI

from code_label_img.config import Config
from code_label_img.utils import encode_image_to_data_url


class LLMClient:
    """封装OpenAI SDK，支持文本对话、多模态（图片输入）和function calling"""

    def __init__(self, config: Optional[Config] = None):
        self.config = config or Config()
        self.client = OpenAI(
            base_url=self.config.LLM_BASE_URL,
            api_key=self.config.LLM_API_KEY,
        )
        self.model_name = self.config.LLM_MODEL_NAME
        self.temperature = self.config.LLM_TEMPERATURE
        self.enable_thinking = self.config.LLM_ENABLE_THINKING

    def chat(
        self,
        messages: list[dict],
        tools: Optional[list[dict]] = None,
        temperature: Optional[float] = None,
        enable_thinking: Optional[bool] = None,
    ) -> dict:
        """
        发送聊天请求（不设置 max_tokens，由模型自行处理）

        Args:
            messages: 消息列表
            tools: 可调用的工具列表(function calling schema)
            temperature: 生成温度
            enable_thinking: 是否启用思考模式，None 时使用实例默认值

        Returns:
            LLM响应字典，包含 content 和/或 tool_calls
        """
        kwargs = {
            "model": self.model_name,
            "messages": messages,
            "temperature": temperature or self.temperature,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        _thinking = enable_thinking if enable_thinking is not None else self.enable_thinking
        if _thinking:
            kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": True}}

        response = self.client.chat.completions.create(**kwargs)

        choice = response.choices[0]
        result = {
            "content": choice.message.content or "",
            "finish_reason": choice.finish_reason,
        }

        # 捕获思考过程（reasoning 字段由 chat_template_kwargs.enable_thinking 激活后返回）
        thinking = getattr(choice.message, "reasoning", None)
        if thinking:
            result["thinking"] = thinking

        if choice.message.tool_calls:
            result["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": tc.type,
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in choice.message.tool_calls
            ]

        return result

    def chat_with_images(
        self,
        text: str,
        image_paths: list[str],
        system_prompt: Optional[str] = None,
        enable_thinking: Optional[bool] = None,
        image_labels: Optional[list[str]] = None,
        after_images_text: Optional[str] = None,
    ) -> dict:
        """
        发送多模态请求（文本+多张图片），图片自动按最长边缩放

        Args:
            image_labels: 每张图片前的说明文字，长度需与 image_paths 一致。
                          如 ["原图", "标注可视化图"]，会在对应图片前插入文本标注。
            after_images_text: 所有图片之后追加的文本（如字段标注状态说明）。
        """
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        content = [{"type": "text", "text": text}]
        for i, image_path in enumerate(image_paths):
            # 如果提供了图片说明，在图片前插入文本标注
            if image_labels and i < len(image_labels) and image_labels[i]:
                content.append({"type": "text", "text": f"\n**{image_labels[i]}：**\n"})
            image_url = encode_image_to_data_url(image_path)
            content.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": image_url
                    },
                }
            )
        if after_images_text:
            content.append({"type": "text", "text": after_images_text})

        messages.append({"role": "user", "content": content})
        return self.chat(messages=messages, enable_thinking=enable_thinking)
