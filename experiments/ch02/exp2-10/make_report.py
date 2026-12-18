"""
生成实验 2-10 的可视化 HTML 报告（供关键过程截图）。

读取 output/ 下的快照与结果，渲染成一份深色科技风报告页，
包含：联网搜索结果、抓取的网页材料、六策略对比表、最终回答。
生成的 HTML 可用 Edge --headless --screenshot 截成 PNG。
"""
import html
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output")

STRATEGY_CN = {
    "no_compression": "① 无压缩（基线）",
    "individual": "② 逐页摘要",
    "combined": "③ 合并摘要",
    "context_aware": "④ 上下文感知摘要",
    "citations": "⑤ 带引用的上下文感知",
    "windowed": "⑥ 窗口化上下文",
}


def load(name, default):
    p = os.path.join(OUT, name)
    if not os.path.exists(p):
        return default
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def esc(s):
    return html.escape(str(s))


def build_focused(kind):
    """生成聚焦截图页：kind='table' 只看对比表+回答；kind='source' 只看搜索与材料。"""
    exp = load("experiment_result.json", {"results": [], "model": "?", "budget": 0, "task": ""})
    pages_doc = load("web_pages.json", {"pages": [], "fetched_at": ""})
    search_doc = load("bing_search_results.json", {"results": [], "queries": [], "fetched_at": ""})
    pages = pages_doc.get("pages", [])
    sres = search_doc.get("results", [])
    results = exp.get("results", [])
    seen, uniq = set(), []
    for r in sres:
        if r["url"] not in seen:
            seen.add(r["url"]); uniq.append(r)

    if kind == "table":
        rows = []
        for r in results:
            if r["overflows"]:
                status, mapping = '<span class="bad red">溢出失败</span>', "—"
            elif r.get("answer_failed"):
                status, mapping = '<span class="bad amber">兜底</span>', f"<b class='map'>{r['mapping'].get('correct',0)}/7</b>"
            else:
                status, mapping = '<span class="bad green">模型正常</span>', f"<b class='map'>{r['mapping'].get('correct',0)}/7</b>"
            rows.append(f"<tr><td class='sname'>{esc(STRATEGY_CN.get(r['strategy'],r['strategy']))}</td>"
                        f"<td>{status}</td><td>{r['main_tokens']}</td><td><b>{r['ratio']:.1%}</b></td>"
                        f"<td>{r['compressed_chars']}</td><td>{r['summary_tokens']}</td><td>{mapping}</td></tr>")
        cards = []
        for r in results:
            ans = r.get("final_answer") or "（溢出，未生成回答）"
            if len(ans) > 320: ans = ans[:320] + " …"
            color = "red" if r["overflows"] else ("amber" if r.get("answer_failed") else "green")
            cards.append(f"<div class='ans-card {color}'><div class='ans-h'>{esc(STRATEGY_CN.get(r['strategy'],r['strategy']))}"
                         f"<span>{('映射 '+str(r['mapping'].get('correct',0))+'/7') if r.get('mapping') else '溢出'}</span></div>"
                         f"<pre>{esc(ans)}</pre></div>")
        body = (f"<div class='hero'><h1>③ 六种压缩策略对比 + ④ 最终回答</h1><div class='sub'>"
                f"模型 {esc(exp.get('model'))}（96K）· 预算 {esc(exp.get('budget'))} tok · 真实联网材料 11 步</div></div>"
                f"<h2>六种压缩策略核心指标</h2><table><thead><tr><th>策略</th><th>状态</th><th>主模型tok</th>"
                f"<th>字符压缩率</th><th>压缩字符</th><th>摘要tok</th><th>人物-职务</th></tr></thead><tbody>{''.join(rows)}</tbody></table>"
                f"<h2>各策略最终回答（人物 → 职务）</h2><div class='grid'>{''.join(cards)}</div>"
                f"<div class='foot'>教学点：压缩的是输入，检验的是任务信息。字符压到 5% 的合并/上下文感知只剩 1/7 人；"
                f"窗口化 26.7% 保住 4/7，是最佳折中；带引用字符最高却仍受噪声干扰。</div>")
    else:  # source
        items = "".join(f"<li><span class='tag'>{esc(r.get('query',''))}</span> {esc(r['title'][:56])}<br><small>{esc(r['url'][:84])}</small></li>"
                        for r in uniq[:18])
        pcards = []
        for i, p in enumerate(pages, 1):
            t = p["text"][:300] + (" …" if len(p["text"]) > 300 else "")
            pcards.append(f"<div class='page-card'><div class='page-h'>#{i} {esc(p['label'])}<span>{len(p['text'])} 字</span></div>"
                          f"<div class='page-b'>{esc(t)}</div></div>")
        body = (f"<div class='hero'><h1>① 真实联网搜索 + ② 网页材料抽取</h1><div class='sub'>"
                f"Bing 搜索 {len(uniq)} 条（去重）· 抓取权威网页 {len(pages)} 页 · 抓取时间 {esc(search_doc.get('fetched_at','-'))}</div></div>"
                f"<h2>Bing 搜索结果（3 组查询词）</h2><ul>{items}</ul>"
                f"<h2>抓取网页正文（信息抽取后，去导航噪声）</h2><div class='grid'>{''.join(pcards)}</div>"
                f"<div class='foot'>研究任务：{esc(exp.get('task'))} ｜ 全部材料真实联网获取，六种策略共享同一份（控制变量）</div>")

    css = """<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8"><style>
*{{box-sizing:border-box;margin:0;padding:0}}body{{background:#0d1117;color:#e6edf3;font-family:"Microsoft YaHei",sans-serif;padding:40px 48px;max-width:1400px;margin:auto}}
.hero{{border-left:5px solid #2f81f7;padding:8px 0 8px 18px}}h1{{font-size:28px}}.sub{{color:#8b949e;font-size:15px;margin-top:8px}}
h2{{font-size:20px;margin:28px 0 14px;color:#79c0ff;border-bottom:1px solid #30363d;padding-bottom:8px}}
table{{width:100%;border-collapse:collapse;font-size:15px;table-layout:fixed}}th{{background:#1f6feb;color:#fff;padding:11px 8px;text-align:center}}td{{border-bottom:1px solid #30363d;padding:10px 8px;text-align:center}}td.sname{{text-align:left}}
.sname{{font-weight:600}}.map{{color:#3fb950}}.bad{{padding:3px 10px;border-radius:10px;font-size:13px;font-weight:700}}
.bad.green{{background:#1a3a28;color:#3fb950}}.bad.red{{background:#3d1d1d;color:#f85149}}.bad.amber{{background:#3d2f12;color:#d29922}}
.grid{{display:grid;grid-template-columns:1fr 1fr;gap:12px}}.page-card,.ans-card{{background:#161b22;border:1px solid #30363d;border-radius:8px;overflow:hidden}}
.page-h,.ans-h{{background:#21262d;padding:9px 13px;font-size:14px;font-weight:600;display:flex;justify-content:space-between}}.page-h span,.ans-h span{{color:#8b949e;font-weight:400;font-size:12px}}
.page-b{{padding:11px 13px;font-size:13px;line-height:1.7;color:#c9d1d9}}pre{{padding:11px 13px;font-size:13px;line-height:1.6;white-space:pre-wrap;color:#c9d1d9;font-family:Consolas,monospace}}
.ans-card.green{{border-left:4px solid #3fb950}}.ans-card.red{{border-left:4px solid #f85149}}.ans-card.amber{{border-left:4px solid #d29922}}
ul{{list-style:none}}li{{background:#161b22;border:1px solid #30363d;border-radius:6px;padding:8px 12px;margin-bottom:6px;font-size:13px;line-height:1.6}}li small{{color:#6e7681}}.tag{{background:#1f3a5f;color:#79c0ff;padding:1px 7px;border-radius:5px;font-size:11px;margin-right:6px}}
.foot{{color:#8b949e;font-size:13px;margin-top:26px;border-top:1px solid #30363d;padding-top:14px;line-height:1.6}}
</style></head><body>"""
    doc = css + body + "</body></html>"
    out_path = os.path.join(OUT, f"report_{kind}.html")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(doc)
    print(out_path)


def build():
    exp = load("experiment_result.json", {"results": [], "model": "?", "budget": 0, "task": ""})
    pages_doc = load("web_pages.json", {"pages": [], "fetched_at": ""})
    search_doc = load("bing_search_results.json", {"results": [], "queries": [], "fetched_at": ""})
    pages = pages_doc.get("pages", [])
    sres = search_doc.get("results", [])
    results = exp.get("results", [])

    # 去重后的搜索结果
    seen, uniq = set(), []
    for r in sres:
        if r["url"] not in seen:
            seen.add(r["url"])
            uniq.append(r)

    # 对比表
    rows = []
    for r in results:
        if r["overflows"]:
            status, mapping = '<span class="bad red">溢出</span>', "—"
        elif r.get("answer_failed"):
            status, mapping = '<span class="bad amber">兜底</span>', f"{r['mapping'].get('correct',0)}/7"
        else:
            status, mapping = '<span class="bad green">正常</span>', f"{r['mapping'].get('correct',0)}/7"
        rows.append(
            f"<tr><td class='sname'>{esc(STRATEGY_CN.get(r['strategy'], r['strategy']))}</td>"
            f"<td>{status}</td><td>{r['iterations']}</td><td>{r['main_tokens']}</td>"
            f"<td><b>{r['ratio']:.1%}</b></td><td>{r['compressed_chars']}</td>"
            f"<td>{r['summary_tokens']}</td><td class='map'>{mapping}</td></tr>"
        )

    # 最终回答卡片（每策略）
    answer_cards = []
    for r in results:
        ans = r.get("final_answer") or "（未生成：溢出）"
        if len(ans) > 500:
            ans = ans[:500] + " …"
        color = "red" if r["overflows"] else ("amber" if r.get("answer_failed") else "green")
        answer_cards.append(
            f"<div class='ans-card {color}'><div class='ans-h'>"
            f"{esc(STRATEGY_CN.get(r['strategy'], r['strategy']))}"
            f"<span>{('映射 '+str(r['mapping'].get('correct',0))+'/7') if r.get('mapping') else '溢出'}</span></div>"
            f"<pre>{esc(ans)}</pre></div>"
        )

    # 网页材料卡片
    page_cards = []
    for i, p in enumerate(pages, 1):
        t = p["text"]
        if len(t) > 260:
            t = t[:260] + " …"
        page_cards.append(
            f"<div class='page-card'><div class='page-h'>#{i} {esc(p['label'])}"
            f"<span>{len(p['text'])} 字</span></div><div class='page-b'>{esc(t)}</div></div>"
        )

    search_items = "".join(
        f"<li><span class='tag'>{esc(r.get('query',''))}</span> "
        f"{esc(r['title'][:52])}<br><small>{esc(r['url'][:78])}</small></li>"
        for r in uniq[:14]
    )

    tpl = """<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">
<style>
*{{box-sizing:border-box;margin:0;padding:0}}
body{{background:#0d1117;color:#e6edf3;font-family:"Microsoft YaHei","Segoe UI",sans-serif;padding:36px 44px;max-width:1280px;margin:auto}}
.hero{{border-left:5px solid #2f81f7;padding:8px 0 8px 18px;margin-bottom:8px}}
h1{{font-size:30px;letter-spacing:.5px}}
.sub{{color:#8b949e;font-size:14px;margin-top:6px}}
.kpis{{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin:22px 0}}
.kpi{{background:#161b22;border:1px solid #30363d;border-radius:10px;padding:14px 16px}}
.kpi .v{{font-size:26px;color:#58a6ff;font-weight:700}}
.kpi .l{{font-size:12px;color:#8b949e;margin-top:4px}}
h2{{font-size:19px;margin:26px 0 12px;color:#79c0ff;border-bottom:1px solid #30363d;padding-bottom:7px}}
table{{width:100%;border-collapse:collapse;font-size:14px;table-layout:fixed}}
th{{background:#1f6feb;color:#fff;padding:10px 8px;text-align:center}}
td{{border-bottom:1px solid #30363d;padding:9px 8px;text-align:center}}
td.sname{{text-align:left}}
tr:hover td{{background:#161b22}}
.sname{{font-weight:600;color:#e6edf3}}
.map{{font-weight:700;color:#3fb950}}
.grid{{grid-template-columns:1fr 1fr}}
.bad{{display:inline-block;padding:2px 9px;border-radius:10px;font-size:12px;font-weight:700}}
.bad.green{{background:#1a3a28;color:#3fb950}}
.bad.red{{background:#3d1d1d;color:#f85149}}
.bad.amber{{background:#3d2f12;color:#d29922}}
.grid{{display:grid;grid-template-columns:1fr 1fr;gap:12px}}
.page-card,.ans-card{{background:#161b22;border:1px solid #30363d;border-radius:8px;overflow:hidden}}
.page-h,.ans-h{{background:#21262d;padding:8px 12px;font-size:13px;font-weight:600;display:flex;justify-content:space-between}}
.page-h span,.ans-h span{{color:#8b949e;font-weight:400;font-size:12px}}
.page-b{{padding:10px 12px;font-size:12px;line-height:1.7;color:#c9d1d9}}
pre{{padding:10px 12px;font-size:12px;line-height:1.6;white-space:pre-wrap;color:#c9d1d9;font-family:Consolas,monospace}}
.ans-card.green{{border-left:4px solid #3fb950}}.ans-card.red{{border-left:4px solid #f85149}}.ans-card.amber{{border-left:4px solid #d29922}}
ul{{list-style:none}}li{{background:#161b22;border:1px solid #30363d;border-radius:6px;padding:7px 12px;margin-bottom:6px;font-size:12px;line-height:1.6}}
li small{{color:#6e7681}}.tag{{background:#1f3a5f;color:#79c0ff;padding:1px 7px;border-radius:5px;font-size:11px;margin-right:6px}}
.foot{{color:#6e7681;font-size:12px;margin-top:24px;border-top:1px solid #30363d;padding-top:12px}}
"""
    doc = f"""<html><head><meta charset="utf-8"><style>{tpl}</style></head><body>
<div class="hero"><h1>实验 2-10 · 六种上下文压缩策略对比</h1>
<div class="sub">真实联网搜索 DeepSeek 公开高管 · 模型 {esc(exp.get('model'))}（96K 上下文）· 抓取 {esc(search_doc.get('fetched_at','-'))}</div></div>
<div class="kpis">
<div class="kpi"><div class="v">{len(uniq)}</div><div class="l">Bing 搜索命中（去重）</div></div>
<div class="kpi"><div class="v">{len(pages)}</div><div class="l">抓取网页材料</div></div>
<div class="kpi"><div class="v">{sum(len(p['text']) for p in pages)}</div><div class="l">原始材料字符</div></div>
<div class="kpi"><div class="v">{esc(exp.get('budget'))}</div><div class="l">上下文预算 token</div></div>
</div>
<h2>① 真实联网搜索结果（Bing · 去重展示）</h2><ul>{search_items}</ul>
<h2>② 抓取的网页正文（信息抽取后）</h2><div class="grid">{''.join(page_cards)}</div>
<h2>③ 六种压缩策略对比表</h2>
<table><thead><tr><th>策略</th><th>状态</th><th>轮数</th><th>主模型tok</th><th>字符比</th><th>压缩字符</th><th>摘要tok</th><th>人物-职务</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table>
<h2>④ 各策略最终回答（人物 → 职务）</h2><div class="grid">{''.join(answer_cards)}</div>
<div class="foot">任务：{esc(exp.get('task'))} ｜ 控制变量：六种策略共享同一份真实联网材料 ｜ 数据源：Bing 搜索 + 权威报道正文抓取</div>
</body></html>"""
    out_path = os.path.join(OUT, "report.html")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(doc)
    print(out_path)


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] in ("table", "source"):
        build_focused(sys.argv[1])
    else:
        build()
