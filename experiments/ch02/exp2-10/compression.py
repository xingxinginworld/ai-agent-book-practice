"""
实验 2-10 的核心：六种上下文压缩策略（对齐原书）。

六种策略（别名与原书一致）：
    1) no_compression 无压缩：工具原文直接进上下文（基线，易溢出）
    2) individual     逐页摘要：每条工具结果单独摘要再拼接（保页内细节，丢跨页关系）
    3) combined       合并摘要：全部拼接后做一次总摘要（顾全局，丢页级归属）
    4) context_aware  上下文感知摘要：带任务查询做聚焦摘要（相关性好）
    5) citations      带引用的上下文感知：在 #4 基础上保留来源链接（利于追问）
    6) windowed       窗口化：最近一条保留全文，更早的压缩（细节/效率折中）

设计约定（本仓库的轻量实现）：
    - 输入是一组 ToolStep（见 mock_web.py），每个 step 有 content 与 source。
    - 输出 (context_text, stats)：context_text 是要拼进最终提问的“压缩后上下文”，
      stats 记录原始/压缩字符数与摘要调用的 token 开销。
    - 摘要调用走本地 LLM，带“自检 + 重试 + 规则兜底”，对抗 miniCPM 的指令跟随抖动：
      若模型跑偏（输出空、输出过短、复述原文），则回退到确定性的规则摘要。
"""

import re
import llm_client

STRATEGIES = [
    "no_compression",
    "individual",
    "combined",
    "context_aware",
    "citations",
    "windowed",
]

STRATEGY_CN = {
    "no_compression": "① 无压缩（基线）",
    "individual": "② 逐页摘要",
    "combined": "③ 合并摘要",
    "context_aware": "④ 上下文感知摘要",
    "citations": "⑤ 带引用的上下文感知",
    "windowed": "⑥ 窗口化上下文",
}

# 摘要系统提示：强调“只输出摘要正文、保留人物与归属、不分析不解释”
_SUMMARY_SYS = (
    "你是上下文压缩助手。把给定材料压缩成简短摘要，只输出摘要正文本身。"
    "硬性要求：保留出现的人名、机构名和当前归属关系；保留能表明时间的词；"
    "不要写“以下是摘要/这段材料讲的是”这类引导语，也不要分析问题。"
)

# 带任务的聚焦摘要
_FOCUS_SYS = (
    "你是上下文压缩助手。围绕给定任务压缩材料，只输出摘要正文本身。"
    "硬性要求：只保留与任务相关的人物、机构与当前归属事实；"
    "若材料互相矛盾，如实写出两种说法及各自来源；"
    "不要写引导语，也不要分析问题。"
)


def _rule_summary(text: str, max_chars: int = 160) -> str:
    """
    确定性规则兜底：抽取含“当前/目前/现任/归属/离开/创办/加入/首席/总裁/CEO”等
    关键信号的句子，拼成摘要。小模型跑偏时用它保证仍有信息进入上下文。
    """
    sentences = re.split(r"(?<=[。！？；])", text)
    key = ("当前", "目前", "现任", "归属", "离开", "创办", "加入",
           "首席", "总裁", "CEO", "截至", "副", "创始人", "仍然", "仍在")
    picked = [s.strip() for s in sentences if any(k in s for k in key) and s.strip()]
    out = "".join(picked) if picked else text[:max_chars]
    # 真正限长：兜底也必须体现“压缩”，否则逐页摘要会退化成原文拼接。
    return out[:max_chars]


def _looks_off(raw: str, source_text: str) -> bool:
    """自检：输出是否明显跑偏（空 / 引导语 / 原样复述整段）。"""
    if not raw or len(raw) < 12:
        return True
    lead = ("以下是", "这段材料", "摘要如下", "该文本", "这段文字主要",
            "根据提供", "我来", "好的", "分析")
    if raw.startswith(lead):
        return True
    # 原样复述：与原文高度重合且几乎没压缩
    if len(raw) >= len(source_text) * 0.9:
        return True
    return False


def _summarize(text: str, system: str, max_tokens: int = 300,
               with_source: str = "", keep_source: bool = False,
               task: str = "") -> tuple:
    """
    调 LLM 做一次摘要，返回 (摘要文本, token统计)。
    失败/跑偏则用规则兜底。
    注意：聚焦任务只放进 system，不塞进材料正文，
    否则 miniCPM 会把“任务：…”当材料复述，污染上下文。
    """
    sys_msg = system
    if task:
        sys_msg = f"{system}\n当前任务（压缩须围绕它）：{task}"
    prompt = f"材料：\n{text}"
    if with_source:
        prompt += f"\n来源链接：{with_source}"
    if keep_source:
        prompt += "\n请在摘要末尾保留来源链接。"
    res = llm_client.call(prompt, system=sys_msg, max_tokens=max_tokens)
    if res["ok"] and not _looks_off(res["text"], text):
        return res["text"], res
    # 兜底：规则摘要（保留来源链接则附上）
    fb = _rule_summary(text)
    if keep_source and with_source:
        fb += f" [来源:{with_source}]"
    res["text"] = fb
    res["fallback"] = True
    return fb, res


def _join(steps, texts):
    """把每步的（标题/来源 → 摘要）拼成可读上下文。"""
    parts = []
    for step, txt in zip(steps, texts):
        head = f"[{step.tool}:{step.arg}]"
        if step.source and step.source != "search":
            head += f"(来源:{step.source})"
        parts.append(f"{head} {txt}")
    return "\n".join(parts)


def compress(steps, strategy: str, task: str):
    """
    执行一种压缩策略。
    返回 (context_text, stats)。
    stats: {original_chars, compressed_chars, ratio, summary_calls,
            summary_fallbacks, summary_tokens}
    """
    if strategy not in STRATEGIES:
        raise ValueError(f"未知策略：{strategy}")
    original_chars = sum(len(s.content) for s in steps)
    summaries = []
    sum_calls = 0
    sum_fallback = 0
    sum_tokens = 0

    if strategy == "no_compression":
        texts = [s.content for s in steps]
        ctx = _join(steps, texts)

    elif strategy == "individual":
        # 每条工具结果单独摘要
        for s in steps:
            txt, st = _summarize(s.content, _SUMMARY_SYS,
                                 with_source=s.source if s.source != "search" else "")
            summaries.append(txt)
            sum_calls += 1
            sum_fallback += int(st.get("fallback", False))
            sum_tokens += st["total_tokens"]
        ctx = _join(steps, summaries)

    elif strategy == "combined":
        # 全部拼接后一次总摘要
        merged = "\n".join(s.content for s in steps)
        txt, st = _summarize(merged, _SUMMARY_SYS, max_tokens=700)
        summaries.append(txt)
        sum_calls += 1
        sum_fallback += int(st.get("fallback", False))
        sum_tokens += st["total_tokens"]
        ctx = f"[合并摘要] {txt}"

    elif strategy == "context_aware":
        # 带任务查询的聚焦摘要（任务放 system，材料正文只放材料）
        merged = "\n".join(s.content for s in steps)
        txt, st = _summarize(merged, _FOCUS_SYS, max_tokens=700, task=task)
        summaries.append(txt)
        sum_calls += 1
        sum_fallback += int(st.get("fallback", False))
        sum_tokens += st["total_tokens"]
        ctx = f"[任务聚焦摘要] {txt}"

    elif strategy == "citations":
        # 聚焦摘要 + 保留来源链接（逐条做，便于保留每条归属的来源）
        for s in steps:
            keep = s.source != "search"
            txt, st = _summarize(
                s.content, _FOCUS_SYS, max_tokens=400, task=task,
                with_source=s.source if keep else "", keep_source=keep)
            summaries.append(txt)
            sum_calls += 1
            sum_fallback += int(st.get("fallback", False))
            sum_tokens += st["total_tokens"]
        ctx = _join(steps, summaries)

    elif strategy == "windowed":
        # 最近一条保留全文，更早的做一次合并摘要（细节/效率折中）
        recent = steps[-1]
        older = steps[:-1]
        if older:
            merged = "\n".join(s.content for s in older)
            txt, st = _summarize(merged, _SUMMARY_SYS, max_tokens=700)
            sum_calls += 1
            sum_fallback += int(st.get("fallback", False))
            sum_tokens += st["total_tokens"]
            older_ctx = f"[更早历史压缩] {txt}"
        else:
            older_ctx = ""
        full = _join([recent], [recent.content])
        ctx = (older_ctx + "\n" + full).strip()

    compressed_chars = len(ctx)
    ratio = compressed_chars / original_chars if original_chars else 0.0
    stats = {
        "original_chars": original_chars,
        "compressed_chars": compressed_chars,
        "ratio": round(ratio, 4),
        "summary_calls": sum_calls,
        "summary_fallbacks": sum_fallback,
        "summary_tokens": sum_tokens,
    }
    return ctx, stats


if __name__ == "__main__":
    # 纯离线自测：不调模型，只看 no_compression 的字符统计
    import mock_web
    steps = mock_web.build_trace()
    ctx, stats = compress(steps, "no_compression", "查归属")
    print(stats)
    print("上下文前 120 字：", ctx[:120])
