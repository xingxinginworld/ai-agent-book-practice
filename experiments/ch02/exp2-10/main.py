"""
实验 2-10 命令行入口：对比六种上下文压缩策略。

用法（在项目根目录执行）：
    python experiments/ch02/exp2-10/main.py --mode list              # 列出六种策略
    python experiments/ch02/exp2-10/main.py --mode demo              # 跑全部策略（实调 Ollama）
    python experiments/ch02/exp2-10/main.py --mode single -s context_aware   # 单策略
    python experiments/ch02/exp2-10/main.py --mode demo --budget 1500         # 自定义预算

新增：--mode article 生成公众号连载 HTML（含摘要）与 900×383 封面 HTML。
"""

import argparse
import os
import sys

# 让脚本能找到同目录模块
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import web_search
import compression
import agent

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "output")


def mode_search():
    """真实联网搜索模式：重新抓 Bing + 网页正文，展示数据源概况（供核验/截图）。"""
    print("=" * 90)
    print("联网搜索：DeepSeek 公开的全部高管人员（真实抓取 Bing + 权威报道正文）")
    print("=" * 90)
    sres, pages = web_search.fetch(refresh=True, verbose=True)
    print(f"\n【搜索发现】Bing 命中 {len(sres)} 条结果（3 组查询词）")
    seen = set()
    for r in sres:
        if r["url"] in seen:
            continue
        seen.add(r["url"])
        print(f"  · {r['title'][:46]}  ->  {r['url'][:60]}")
    print(f"\n【网页正文】抓取/补齐 {len(pages)} 页，合计 {sum(len(p['text']) for p in pages)} 字符")
    for p in pages:
        print(f"  · {p['label']:26s} {len(p['text']):5d} 字  {p['url'][:52]}")
    covered = " ".join(p["text"] for p in pages)
    print("\n【高管覆盖核验】")
    for name in web_search.GROUND_TRUTH:
        print(f"  · {name}: {'✓ 命中' if name in covered else '✗ 缺失'}")
    print(f"\n快照：{web_search.SEARCH_CACHE}")
    print(f"      {web_search.PAGE_CACHE}")


def mode_list():
    print("实验 2-10 的六种压缩策略：\n")
    for s in compression.STRATEGIES:
        print(f"  - {s:16s} {compression.STRATEGY_CN[s]}")
    print("\n对比指标：字符压缩率 / 主模型 token / 迭代轮数 / 窗口溢出 / 人物-职务映射保留度")
    print(f"固定研究轨迹：{len(web_search.build_trace())} 步（真实联网抓取，六种策略共享，控制变量）")


def _fmt_row(r):
    ok = "✅" if r.success else "❌溢出"
    mapping = f"{r.mapping.get('correct', 0)}/{len(web_search.GROUND_TRUTH)}" if r.success else "-"
    return (f"| {compression.STRATEGY_CN[r.strategy]} | {ok} | {r.iterations} | "
            f"{r.main_tokens} | {r.ratio:.1%} | {r.overflows} | "
            f"{r.summary_tokens}({r.summary_fallbacks}兜底) | {mapping} |")


def print_table(results):
    print("\n" + "=" * 96)
    print(f"{'策略':<20}{'成功':<8}{'轮数':<6}{'主模型tok':<11}{'字符比':<9}"
          f"{'溢出':<6}{'摘要tok':<12}{'映射'}")
    print("-" * 96)
    for r in results:
        status = "❌溢出" if r.overflows else ("✅兜底" if r.answer_failed else "✅")
        print(f"{compression.STRATEGY_CN[r.strategy]:<20}"
              f"{status:<8}"
              f"{r.iterations:<6}{r.main_tokens:<11}{r.ratio:<9.1%}"
              f"{r.overflows:<6}{r.summary_tokens:<12}"
              f"{(str(r.mapping.get('correct', 0)) + '/' + str(len(web_search.GROUND_TRUTH))) if r.success else '-'}")
    print("=" * 96)
    print("图例：✅=模型正常  ✅兜底=模型多次空返回后改用规则回答  ❌溢出=超过模拟预算")


def mode_demo(strategies, budget):
    st = web_search.stats()
    steps = web_search.build_trace()
    print("=" * 90)
    print("实验 2-10 · 六种上下文压缩策略对比（真实联网搜索 DeepSeek 高管 + 96K 模型）")
    print("=" * 90)
    print(f"模型：{agent.llm_client.model_name()}（96K 上下文）  预算：{budget} tok")
    print(f"数据源：Bing 搜索 {st['search_count']} 条 + 权威网页 {st['page_count']} 页 "
          f"({st['total_chars']} 字符)，抓取时间 {st['fetched_at']}")
    print(f"任务：{agent.TASK}")
    print(f"轨迹：{len(steps)} 步（真实联网材料，六种策略共享，控制变量）\n")
    results = []
    for s in strategies:
        print(f"▶ 运行 {compression.STRATEGY_CN[s]} ...")
        r = agent.run(s, budget=budget, verbose=True)
        results.append(r)
    print_table(results)
    json_path = agent.save_artifacts(results, OUT_DIR)
    print(f"\n📁 结果已保存：{json_path}")
    print(f"📁 各策略上下文：{OUT_DIR}/context_*.txt")

    # 结论（朴素判读）
    ok = [r for r in results if r.success]
    if ok:
        best = min(ok, key=lambda r: r.main_tokens)
        print(f"\n判读：成功生成回答的策略中，【{compression.STRATEGY_CN[best.strategy]}】"
              f"主模型 token 最省（{best.main_tokens}）；字符压缩率最低的是 "
              f"【{compression.STRATEGY_CN[min(ok, key=lambda r: r.ratio).strategy]}】。")
    print("（注意：字符压缩率低 ≠ 主模型 token 少，需结合摘要开销与重复发送次数看；见 README。）")


def mode_single(strategy, budget):
    r = agent.run(strategy, budget=budget, verbose=True)
    print_table([r])
    print(f"\n--- 最终回答（{strategy}）---\n")
    print(r.final_answer or "（未生成：可能已溢出）")
    agent.save_artifacts([r], OUT_DIR)


def main():
    ap = argparse.ArgumentParser(description="实验 2-10：六种上下文压缩策略对比（真实联网搜索 DeepSeek 高管）")
    ap.add_argument("--mode", choices=["search", "list", "demo", "single"], default="list")
    ap.add_argument("-s", "--strategy", default="context_aware",
                    help="single 模式指定策略")
    ap.add_argument("--budget", type=int, default=agent.CONTEXT_BUDGET,
                    help="模拟上下文预算（token），默认 2600")
    args = ap.parse_args()

    if args.mode == "search":
        mode_search()
    elif args.mode == "list":
        mode_list()
    elif args.mode == "demo":
        mode_demo(compression.STRATEGIES, args.budget)
    elif args.mode == "single":
        mode_single(args.strategy, args.budget)


if __name__ == "__main__":
    main()
