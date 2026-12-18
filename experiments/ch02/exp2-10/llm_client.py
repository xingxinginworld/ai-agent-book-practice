"""
统一的本地 LLM 客户端（OpenAI 兼容接口 → Ollama）。

要点：
    1. 关掉原生思考（enable_thinking:false），否则 miniCPM 会把 max_tokens
       全耗在 reasoning 上，content 为空（本实验实测踩过）。
    2. 返回 usage（prompt_tokens / completion_tokens / total_tokens），
       这是 2-10 统计“主模型 token 用量”的数据来源。
"""

import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()  # 读取仓库根 .env（Ollama 端点 / 模型名）

_client = None


def get_client():
    """单例客户端。"""
    global _client
    if _client is None:
        _client = OpenAI(
            api_key=os.getenv("OPENAI_API_KEY", "ollama"),
            base_url=os.getenv("OPENAI_BASE_URL", "http://127.0.0.1:11434/v1"),
            timeout=180,
        )
    return _client


def model_name():
    return os.getenv("OPENAI_MODEL", "minicpm-32k")


def call(prompt: str, system: str = "", max_tokens: int = 600,
         temperature: float = 0.0, retries: int = 2) -> dict:
    """
    调一次模型，返回结构化结果。
    返回：{text, prompt_tokens, completion_tokens, total_tokens, ok}
    """
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    last = {"text": "", "prompt_tokens": 0, "completion_tokens": 0,
            "total_tokens": 0, "ok": False}
    for attempt in range(retries + 1):
        try:
            resp = get_client().chat.completions.create(
                model=model_name(),
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                extra_body={"enable_thinking": False},  # 关键：关思考
            )
            msg = resp.choices[0].message
            text = (msg.content or "").strip()
            usage = resp.usage
            last = {
                "text": text,
                "prompt_tokens": getattr(usage, "prompt_tokens", 0) or 0,
                "completion_tokens": getattr(usage, "completion_tokens", 0) or 0,
                "total_tokens": getattr(usage, "total_tokens", 0) or 0,
                "ok": bool(text),
            }
            if last["ok"]:
                return last
        except Exception as exc:  # noqa: BLE001 - 网络抖动重试
            last["error"] = str(exc)
    return last
