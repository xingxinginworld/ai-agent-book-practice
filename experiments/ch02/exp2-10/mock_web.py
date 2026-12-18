"""
实验 2-10 的模拟网页数据源（mock web）。

为什么用 mock：
    原书 2-10 用真实 Serper 搜索 + Kimi K3，任务漂移大、依赖联网与 Key。
    本仓库定位“轻量本地、可复现”，因此把网页内容固化为一份教学用数据，
    让六种压缩策略面对【完全相同的一批工具返回】——这是对照实验的控制变量，
    比原书“各组搜索过程也会变化”更利于归因（差异只来自压缩策略）。

重要声明：
    下面的网页文本是【教学用模拟数据】，人物归属为演示压缩对信息保留的影响
    而设置，不代表真实事实；其中故意埋了一处矛盾（Pamela Vagata 的两种归属），
    用于复现原书“同一人在不同策略下归属互相矛盾”的核验方法。
"""

from dataclasses import dataclass, field

# ---------------------------------------------------------------------------
# 模拟网页片段：每条都有 url / title / text（text 含噪声，模拟真实网页冗长）
# ---------------------------------------------------------------------------
PAGES = {
    "p1": {
        "url": "https://mock.example.com/profile/altman",
        "title": "Sam Altman 人物档案",
        "text": (
            "（网页正文）本站收录了大量人物资料与历史沿革。Sam Altman 是 OpenAI 的联合创始人，"
            "目前担任首席执行官（CEO）。他在 2019 年从 Y Combinator 总裁职位卸任后专注于 OpenAI。"
            "需要提醒的是，本文提到的融资轮次、办公地点与会议安排均为背景信息，与当前主题关系不大。"
            "另有段落讨论旧金山气候与通勤时间，此处不再展开。综合多方资料，截至本页更新时间，"
            "Sam Altman 的当前归属为 OpenAI，职务 CEO。"
        ),
    },
    "p2": {
        "url": "https://mock.example.com/profile/brockman",
        "title": "Greg Brockman 近况",
        "text": (
            "（网页正文）Greg Brockman 是 OpenAI 联合创始人，现任总裁（President），此前担任 CTO。"
            "页面用较多篇幅回顾了他在 Stripe 的早期工作经历，以及 2015 年参与创立 OpenAI 的过程。"
            "中间插入了一段关于开发者大会日程与酒店预订的说明，属于无关噪声。"
            "关键的当前事实是：Greg Brockman 仍在 OpenAI 任职，归属为 OpenAI。"
        ),
    },
    "p3": {
        "url": "https://mock.example.com/profile/sutskever",
        "title": "Ilya Sutskever 离职追踪",
        "text": (
            "（网页正文）Ilya Sutskever 曾是 OpenAI 联合创始人兼首席科学家。2024 年 5 月他宣布离开 OpenAI，"
            "随后创办了新公司 Safe Superintelligence（简称 SSI），专注于超级智能安全研究。"
            "本页还罗列了他早年在 Google Brain 的论文引用、几次公开演讲的地点，以及一段与主题无关的招聘广告。"
            "请注意区分“过去在 OpenAI”与“当前在 SSI”：截至本页时间，他的当前归属是 SSI，而非 OpenAI。"
        ),
    },
    "p4": {
        "url": "https://mock.example.com/profile/musk",
        "title": "Elon Musk 与 OpenAI 的关系",
        "text": (
            "（网页正文）Elon Musk 是 OpenAI 早期联合创始人之一，但已于 2018 年退出董事会，"
            "此后创立 xAI 等公司。页面大量篇幅用于介绍特斯拉与 SpaceX 的业务，属于背景噪声。"
            "有一段专门澄清：Musk 与 OpenAI 目前无任职关系，其当前归属应记为 xAI。"
            "另有关于火箭发射时间的表格，与本任务无关。"
        ),
    },
    "p5": {
        "url": "https://mock.example.com/profile/vagata-a",
        "title": "Pamela Vagata 职业动态（来源 A）",
        "text": (
            "（网页正文）Pamela Vagata 是 OpenAI 早期成员之一。根据来源 A 的报道，她近期加入了 Pebblebed，"
            "参与新一代推理基础设施的建设。页面同时提到若干早期创业经历与一段行业会议综述。"
            "本来源给出的当前归属是：Pebblebed。"
        ),
    },
    "p6": {
        "url": "https://mock.example.com/profile/vagata-b",
        "title": "Pamela Vagata 职业动态（来源 B，存在冲突）",
        "text": (
            "（网页正文）另一来源 B 声称 Pamela Vagata 目前在 Stripe 工作，负责开发者平台相关项目。"
            "这条消息与来源 A 的 Pebblebed 相互矛盾，正是本实验要观察的现象：当压缩丢掉来源链接时，"
            "不同策略可能保留不同的说法。页面其余部分为行业八卦与招聘信息，可视为噪声。"
            "本来源给出的当前归属是：Stripe。"
        ),
    },
}

# 模拟搜索查询：每个 query 命中若干页面 id
SEARCH_INDEX = {
    "OpenAI 联合创始人 现状": ["p1", "p2", "p3", "p4"],
    "Pamela Vagata 现在在哪": ["p5", "p6"],
}

# ---------------------------------------------------------------------------
# 固定研究轨迹：六种策略面对完全相同的工具调用序列（控制变量）
# 每一步要么 search（返回摘要行），要么 read_page（返回网页全文）
# ---------------------------------------------------------------------------
@dataclass
class ToolStep:
    """一步工具调用：tool 名、参数、以及工具返回文本。"""
    tool: str
    arg: str
    content: str
    source: str = ""


def build_trace():
    """构造固定轨迹：先两次搜索，再逐页精读。返回 List[ToolStep]。"""
    trace = []
    for query, page_ids in SEARCH_INDEX.items():
        # 搜索返回：每页标题 + url + 摘要句（模拟搜索结果列表）
        lines = [f"搜索「{query}」结果："]
        for pid in page_ids:
            page = PAGES[pid]
            lines.append(f"- {page['title']} {page['url']}")
        trace.append(ToolStep("search", query, "\n".join(lines), "search"))
    for pid, page in PAGES.items():
        trace.append(ToolStep("read_page", pid, page["text"], page["url"]))
    return trace


# ---------------------------------------------------------------------------
# 核验用的“标准答案”：仅用于给最终回答打分，不喂给 Agent
# 矛盾点 Pamela Vagata 接受两种说法之一，故用集合
# ---------------------------------------------------------------------------
GROUND_TRUTH = {
    "Sam Altman": {"OpenAI"},
    "Greg Brockman": {"OpenAI"},
    "Ilya Sutskever": {"SSI"},
    "Elon Musk": {"xAI"},
    "Pamela Vagata": {"Pebblebed", "Stripe"},  # 两种来源互相冲突，任一均可
}


def score_answer(answer: str) -> dict:
    """
    规则打分：最终回答里，多少人物保留了正确归属。
    ——对应原书“回到来源逐项核实人物与职业是否仍对应”的步骤。
    """
    up = answer.upper()
    found, correct, details = 0, 0, []
    for person, accepted in GROUND_TRUTH.items():
        if person.lower() not in answer.lower():
            continue
        found += 1
        ok = any(a.upper() in up for a in accepted)
        correct += int(ok)
        details.append(f"{person}: {'✓' if ok else '✗'}")
    return {"found": found, "correct": correct, "details": details}


if __name__ == "__main__":
    t = build_trace()
    total = sum(len(s.content) for s in t)
    print(f"轨迹步数：{len(t)}，原始字符总数：{total}")
    for i, s in enumerate(t, 1):
        print(f"  {i}. {s.tool}({s.arg}) -> {len(s.content)} 字符")
