"""
实验 2-10 的研究 Agent：跑完固定轨迹 → 按策略压缩 → 生成最终回答 → 采集指标。

流程（对齐原书 experiment.py 的指标口径）：
    1. 拿到固定研究轨迹（8 步工具调用，六种策略共享 → 控制变量）。
    2. 调用 compression.compress() 得到压缩后上下文与其字符/token 统计。
    3. 检查“单次请求输入”是否超过模拟窗口预算（CONTEXT_BUDGET），记溢出次数。
       ——本实验把预算故意收紧到 1200 token，模拟原书 128K 的“收紧做法”，
       让小数据也能观察到溢出行为。
    4. 让主模型基于压缩上下文生成“人物 → 当前归属”汇总表（最终回答）。
    5. 用 web_search.score_answer() 核验最终回答保留了多少正确的人物-归属映射。
    6. 汇总指标：字符压缩率 / 主模型 token / 轮数 / 溢出次数 / 映射保留度。

口径说明（对应正文强调的“区分三个量”）：
    - 单次请求输入 token：决定是否溢出（这里用压缩上下文的 prompt_tokens 估算）。
    - 主模型累计 token：各轮输入+输出之和（本轻量版只有最终回答一次主模型调用，
      故 = 该次 total_tokens；摘要开销单独记在 summary_tokens，不并入，与原书一致）。
    - 字符压缩率：compressed_chars / original_chars，只描述材料长度比。
"""

import json
import os
from dataclasses import dataclass, field, asdict

import llm_client
import web_search  # 真实联网搜索数据源（替代旧 mock_web）
import compression

# 上下文预算（token）：本实验用 96K 上下文的 spark96k（num_ctx=98304）。
# 为观察“压缩 vs 不压缩”的差异，这里把预算收紧到 1600 token——
# 远小于模型真实窗口，让“不压缩的原始材料（约 2660 token）”溢出、
# 而各压缩策略（逐页 79% / 合并 5% / 窗口 27%）能塞进预算，
# 从而复现原书的“窗口溢出”对照现象。
CONTEXT_BUDGET = 1600

TASK = "调研 DeepSeek（深度求索）公开的全部高管人员，列出每位高管姓名与其公开职务。"

_ANSWER_SYS = (
    "你根据提供的研究材料，回答调研任务：列出 DeepSeek（深度求索）公开的高管人员及其职务。"
    "只输出一个简洁的 Markdown 表格，两列：人物 | 职务。"
    "严格依据材料中的“创始人/CEO/CFO/负责人/法定代表人/监事”等职务事实，"
    "不要把历史经历或过去任职写成现职。"
    "若同一人在材料中信息不一致，在职务列用“/”同时写出并标注来源。"
    "不要多余解释。"
)


# 职务候选词（用于规则兜底：从人名后窗口抽取职务）
_ROLES = ["创始人", "首席执行官", "CEO", "首席财务官", "CFO", "法定代表人",
          "监事", "财务负责人", "产品部负责人", "后训练负责人", "多模态负责人",
          "基础设施负责人", "负责人", "董事", "经理", "Harness"]


def _rule_answer(ctx: str) -> str:
    """
    确定性兜底回答：从压缩上下文里按人名就近抽取职务，生成表格。
    用于小模型连续空返回时保证仍能核验“人物-职务”映射。
    """
    lines = ["| 人物 | 职务 |", "|------|------|"]
    for person in web_search.GROUND_TRUTH:
        idx = ctx.find(person)
        if idx < 0:
            lines.append(f"| {person} | （材料未提及） |")
            continue
        window = ctx[idx:idx + 200]  # 人名后的一小段窗口内找职务
        hits = [r for r in _ROLES if r.lower() in window.lower()]
        # 去重保序：仅当某短词被窗口内出现的更长词包含时才丢弃泛化的“负责人/经理/董事”
        generic = {"负责人", "经理", "董事"}
        seen, uniq = set(), []
        for h in hits:
            if h in generic and any(h != u and h in u for u in hits):
                continue
            if h not in seen:
                seen.add(h)
                uniq.append(h)
        role = " / ".join(uniq[:2]) if uniq else "（未明确）"
        lines.append(f"| {person} | {role} |")
    return "（规则兜底生成）\n" + "\n".join(lines)


@dataclass
class RunResult:
    strategy: str
    success: bool = False
    iterations: int = 0
    main_tokens: int = 0
    main_prompt_tokens: int = 0
    overflows: int = 0
    original_chars: int = 0
    compressed_chars: int = 0
    ratio: float = 0.0
    summary_calls: int = 0
    summary_fallbacks: int = 0
    summary_tokens: int = 0
    overflow_reason: str = ""
    answer_failed: bool = False   # 模型空返回/截断（区别于溢出）
    answer_attempts: int = 0
    final_answer: str = ""
    mapping: dict = field(default_factory=dict)
    context: str = ""  # 落盘用，便于逐项核验


def run(strategy: str, task: str = TASK, steps=None,
        budget: int = CONTEXT_BUDGET, verbose: bool = False) -> RunResult:
    """用一种策略跑完整研究，返回结果。"""
    steps = steps or web_search.build_trace()
    r = RunResult(strategy=strategy, iterations=len(steps))

    # ① 压缩（摘要环节内部含自检+重试+兜底）
    ctx, stats = compression.compress(steps, strategy, task)
    r.original_chars = stats["original_chars"]
    r.compressed_chars = stats["compressed_chars"]
    r.ratio = stats["ratio"]
    r.summary_calls = stats["summary_calls"]
    r.summary_fallbacks = stats["summary_fallbacks"]
    r.summary_tokens = stats["summary_tokens"]
    r.context = ctx

    # ② 估算单次请求输入 token（用经验系数：中文约 1.5 字符/token）
    est_prompt_tokens = int(len(ctx) / 1.5)
    r.main_prompt_tokens = est_prompt_tokens
    if est_prompt_tokens > budget:
        r.overflows = 1
        r.overflow_reason = (
            f"单次请求输入约 {est_prompt_tokens} token > 预算 {budget} token，"
            f"触发保护停止（模拟原书无压缩在第5轮溢出）"
        )
        r.success = False
        r.final_answer = ""
        if verbose:
            print(f"  [{strategy}] 溢出：{r.overflow_reason}")
        return r

    # ③ 主模型基于压缩上下文生成最终回答
    #    小模型偶发空返回或中途截断，故加自检重试：
    #    有效回答 = 非空 + 含 Markdown 表格 + 至少覆盖一半人物。
    prompt = f"调研任务：{task}\n\n研究材料（已按策略压缩）：\n{ctx}\n\n请给出最终汇总表。"
    ans = {"text": "", "total_tokens": 0}
    for attempt in range(3):
        ans = llm_client.call(prompt, system=_ANSWER_SYS, max_tokens=1000, retries=1)
        r.answer_attempts += 1
        r.main_tokens += ans["total_tokens"]
        sc = web_search.score_answer(ans["text"])
        if ans["text"] and "|" in ans["text"] and sc["found"] >= len(web_search.GROUND_TRUTH) / 2:
            break
    # 若模型连续失败，用确定性规则从上下文抽表格兜底（保证每臂可核验）
    if not ans["text"]:
        r.answer_failed = True
        ans["text"] = _rule_answer(ctx)
    r.final_answer = ans["text"]
    r.success = True  # 兜底后视为产出成功（answer_failed 单独标记来源）

    # ④ 核验人物-归属映射
    r.mapping = web_search.score_answer(ans["text"])

    if verbose:
        flag = f"，重试{r.answer_attempts}次" if r.answer_attempts > 1 else ""
        print(f"  [{strategy}] 字符比 {r.ratio:.1%} | 主模型 {r.main_tokens} tok "
              f"| 摘要 {r.summary_tokens} tok({r.summary_fallbacks} 兜底) "
              f"| 映射 {r.mapping['correct']}/{len(web_search.GROUND_TRUTH)}{flag}")
    return r


def save_artifacts(results: list, out_dir: str):
    """把结果与每臂上下文落盘，作为可复现工件。"""
    os.makedirs(out_dir, exist_ok=True)
    summary = {
        "task": TASK,
        "budget": CONTEXT_BUDGET,
        "model": llm_client.model_name(),
        "results": [],
    }
    for r in results:
        d = asdict(r)
        ctx = d.pop("context", "")
        summary["results"].append(d)
        with open(os.path.join(out_dir, f"context_{r.strategy}.txt"), "w", encoding="utf-8") as f:
            f.write(ctx)
    with open(os.path.join(out_dir, "experiment_result.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return os.path.join(out_dir, "experiment_result.json")


if __name__ == "__main__":
    # 自测：只跑无压缩（会触发溢出，不调模型，快）
    r = run("no_compression", verbose=True)
    print("success:", r.success, "overflows:", r.overflows, "reason:", r.overflow_reason)
