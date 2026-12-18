"""
实验 2-10 的研究 Agent：跑完固定轨迹 → 按策略压缩 → 生成最终回答 → 采集指标。

流程（对齐原书 experiment.py 的指标口径）：
    1. 拿到固定研究轨迹（8 步工具调用，六种策略共享 → 控制变量）。
    2. 调用 compression.compress() 得到压缩后上下文与其字符/token 统计。
    3. 检查“单次请求输入”是否超过模拟窗口预算（CONTEXT_BUDGET），记溢出次数。
       ——本实验把预算故意收紧到 1200 token，模拟原书 128K 的“收紧做法”，
       让小数据也能观察到溢出行为。
    4. 让主模型基于压缩上下文生成“人物 → 当前归属”汇总表（最终回答）。
    5. 用 mock_web.score_answer() 核验最终回答保留了多少正确的人物-归属映射。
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
import mock_web
import compression

# 故意收紧的模拟上下文预算（token）：原书 128K 是相对 K3 真实 ~1M 的收紧，
# 这里相对 miniCPM 32K 同样收紧，便于在 1500 字符的小数据上观察溢出。
CONTEXT_BUDGET = 1200

TASK = "调研 OpenAI 联合创始人的当前职业归属，列出每位创始人姓名与其当前任职机构。"

_ANSWER_SYS = (
    "你根据提供的研究材料，回答调研任务：列出 OpenAI 联合创始人的当前职业归属。"
    "只输出一个简洁的 Markdown 表格，两列：人物 | 当前归属。"
    "严格依据材料中的“当前/目前/现任/归属”事实，不要把过去的经历写成现职。"
    "若同一人在材料中互相矛盾，在归属列同时写出两种说法并标注来源。"
    "不要多余解释。"
)


# 人物 → 归属公司候选词（用于规则兜底与映射核验）
_COMPANIES = ["OpenAI", "SSI", "Safe Superintelligence", "xAI", "Pebblebed", "Stripe"]


def _rule_answer(ctx: str) -> str:
    """
    确定性兜底回答：从压缩上下文里按人名就近抽取归属，生成表格。
    用于小模型连续空返回时保证仍能核验“人物-归属”映射。
    """
    lines = ["| 人物 | 当前归属 |", "|------|----------|"]
    for person in mock_web.GROUND_TRUTH:
        idx = ctx.find(person)
        if idx < 0:
            lines.append(f"| {person} | （材料未提及） |")
            continue
        window = ctx[idx:idx + 260]  # 人名后的一小段窗口内找公司
        hits = [c for c in _COMPANIES if c.lower() in window.lower()]
        # 去重保序
        seen, uniq = set(), []
        for h in hits:
            if h not in seen:
                seen.add(h)
                uniq.append(h)
        aff = " / ".join(uniq[:2]) if uniq else "（未明确）"
        lines.append(f"| {person} | {aff} |")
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
    steps = steps or mock_web.build_trace()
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
        sc = mock_web.score_answer(ans["text"])
        if ans["text"] and "|" in ans["text"] and sc["found"] >= len(mock_web.GROUND_TRUTH) / 2:
            break
    # 若模型连续失败，用确定性规则从上下文抽表格兜底（保证每臂可核验）
    if not ans["text"]:
        r.answer_failed = True
        ans["text"] = _rule_answer(ctx)
    r.final_answer = ans["text"]
    r.success = True  # 兜底后视为产出成功（answer_failed 单独标记来源）

    # ④ 核验人物-归属映射
    r.mapping = mock_web.score_answer(ans["text"])

    if verbose:
        flag = f"，重试{r.answer_attempts}次" if r.answer_attempts > 1 else ""
        print(f"  [{strategy}] 字符比 {r.ratio:.1%} | 主模型 {r.main_tokens} tok "
              f"| 摘要 {r.summary_tokens} tok({r.summary_fallbacks} 兜底) "
              f"| 映射 {r.mapping['correct']}/{len(mock_web.GROUND_TRUTH)}{flag}")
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
