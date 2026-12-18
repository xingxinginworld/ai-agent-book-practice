# 实验 2-10：六种上下文压缩策略对比（轻量本地可跑版）

> 跟练《深入理解 AI Agent》第 2 章实验 2-10。原书用 Kimi K3 + 真实 Serper 搜索 +
> 128K 收紧预算，追踪约 11 位 OpenAI 联合创始人的当前职业归属，对比六种压缩策略。
> 本仓库版本改用**本地 Ollama（minicpm-32k）+ 固定 mock 网页轨迹**，把六种策略的
> 对照做得更可控、可复现、零联网、零 Key。

## 一、这个实验在练什么

练的是**上下文工程里的“压缩”决策**：当工具返回越堆越长，Harness 在两次模型调用之间
整理下一次请求要带的消息，用更短的摘要/记录/引用替换冗长材料。要同时回答三个问题：

1. **长度与成本**：字符压到多少？主模型累计 token 用了多少？摘要本身又花了多少？
2. **窗口预算**：单次输入是否逼近/超过预算，触发溢出保护？
3. **任务正确性（最容易被忽略）**：压缩后，最终回答里“人物 → 当前归属”的映射
   是否还准确？有没有把过去经历写成现职？互相矛盾的来源有没有被如实保留？

一句话主旨（原书原话）：**“压缩的是输入，检验的是任务信息。”短，不等于好。**

## 二、前置知识

- 六种压缩策略（别名与原书一致）：

  | 别名 | 做法 | 代价 / 风险 |
  |---|---|---|
  | `no_compression` | 网页原文直接进上下文 | 基线，很快溢出 |
  | `individual` | 每条结果单独摘要再拼接 | 保页内细节，丢跨页关系；摘要调用多 |
  | `combined` | 全部拼接后做一次总摘要 | 顾全局，但压太狠会丢人 |
  | `context_aware` | 带任务查询做聚焦摘要 | 相关性好；丢关键信息后模型会“脑补” |
  | `citations` | 在聚焦摘要上保留来源链接 | 利于保真与追问，但上下文更大 |
  | `windowed` | 最近一条留全文、更早的压缩 | 细节与效率折中 |

- 需要区分三个量（正文反复强调）：
  - **单次请求输入 token** → 决定是否溢出（`est_prompt_tokens`）；
  - **主模型累计 token** → 多轮调用用量（`main_tokens`，本版只有最终回答一次主调用）；
  - **字符压缩率** → `compressed_chars / original_chars`，只描述材料长度比，不等于成本。
- 本版把"人物—归属"核验做成可打分的 `score_answer()`：对照 `GROUND_TRUTH`，
  检查最终回答保住了几个人物的正确归属（含 Pamela Vagata 的矛盾双写）。

## 三、环境准备

```bash
# 1) 依赖（openai 1.x + python-dotenv，已在托管 venv 装好）
C:/Users/guanxx/.workbuddy/binaries/python/envs/default/Scripts/python.exe -m pip install -r experiments/ch02/exp2-10/requirements.txt

# 2) 仓库根 .env（已 gitignore，关键四项）
#    OPENAI_API_KEY=ollama
#    OPENAI_BASE_URL=http://127.0.0.1:11434/v1
#    OPENAI_MODEL=minicpm-32k
#    MAX_TOKENS=2000

# 3) 启动 Ollama（务必指向 D:\ollama，否则 ollama list 为空）
#    在你自己的终端（管理员 PowerShell）：
#      $env:OLLAMA_MODELS = "D:\ollama"
#      ollama serve
#    另开窗口确认：ollama list → 应见 minicpm-32k:latest
```

> 本版**无需网络搜索、无需 API Key**：网页内容是仓库内置的 mock 数据（`mock_web.py`）。

## 四、分步操作

在项目根目录 `D:\Program Files\github-repositories\ai-agent-book-practice` 执行：

```bash
PY="C:/Users/guanxx/.workbuddy/binaries/python/envs/default/Scripts/python.exe"

# 第 1 步：列出六种策略（不调模型，秒出）
"$PY" experiments/ch02/exp2-10/main.py --mode list

# 第 2 步：跑全部六种策略对比（实调本地 Ollama，约 1-3 分钟）
"$PY" experiments/ch02/exp2-10/main.py --mode demo

# 第 3 步：单看一种策略（含最终回答全文）
"$PY" experiments/ch02/exp2-10/main.py --mode single -s context_aware

# 第 4 步（可选）：调预算，观察溢出边界变化
"$PY" experiments/ch02/exp2-10/main.py --mode demo --budget 1500
```

产物在 `experiments/ch02/exp2-10/output/`：
- `experiment_result.json`：六臂全部指标 + 最终回答 + 映射核验；
- `context_*.txt`：每臂压缩后实际送进模型的上下文（可逐项核验信息是否还在）。

## 五、代码结构与中文注释

| 文件 | 作用 |
|---|---|
| `mock_web.py` | 模拟网页数据 + 固定 8 步研究轨迹 + `score_answer()` 映射核验。埋了 Pamela Vagata 的 Pebblebed/Stripe 矛盾点 |
| `llm_client.py` | 本地 Ollama 客户端（关思考、返回 usage）。**关 `enable_thinking` 是关键**，否则输出全进 reasoning、content 为空 |
| `compression.py` | 六种压缩策略实现；摘要带“自检 + 重试 + 规则兜底”三道防线 |
| `agent.py` | 跑轨迹 → 压缩 → 溢出检测 → 生成回答 → 核验映射；回答也有规则兜底 |
| `main.py` | CLI：`list` / `demo` / `single` |

三个关键设计（对应正文"压缩发生在两次模型调用之间"）：

```python
# 1) 固定轨迹：六种策略面对完全相同的 8 步工具返回（控制变量）
steps = mock_web.build_trace()

# 2) 六种策略的“压缩发生在两次模型调用之间”：
#    individual   每条工具结果单独摘要再拼接
#    combined     全部拼一次总摘要
#    context_aware 带任务聚焦摘要（任务放 system，材料放 user）
#    citations    聚焦摘要 + 保留来源链接
#    windowed     最近一条保留全文，更早的合并压缩

# 3) 区分三个量（正文反复强调）：
#    字符压缩率 = compressed_chars / original_chars   （只描述材料长度比）
#    主模型 token = 最终回答调用 total_tokens          （摘要开销单列，不并入）
#    溢出 = est_prompt_tokens > CONTEXT_BUDGET        （单次输入决定是否触顶）
```

## 六、踩坑与排错

1. **`ollama` 命令找不到 / `ollama list` 为空**：模型在 `D:\ollama`，需先设
   `OLLAMA_MODELS=D:\ollama` 再启动服务（本机实测 `spark96k` / `minicpm-32k` 都在）。
2. **模型返回 content 为空**：miniCPM 把 token 耗在 `reasoning` 上——必须
   `extra_body={"enable_thinking": False}`（`llm_client.py` 已处理）。
3. **聚焦摘要污染上下文**：把"任务：…"塞进材料正文，miniCPM 会连任务前缀一起复述，
   导致 `citations` 臂字符比 >100%。修法：任务只放 system（本版已修）。
4. **小模型最终回答偶发空/截断**：加"表格+覆盖人数"自检重试（≤3 次），仍失败则
   用 `_rule_answer()` 从上下文按人名抽归属生成表格兜底，并在表格标 `✅兜底`。
5. **字符压缩率不能直接当成本看**：`combined` 字符压到 7%，但摘要本身烧了 1432 token；
   且压缩过头会丢人物（见实测）。这正是本实验最想让你亲眼看到的反直觉点。

## 七、实测现象与解读（本地 minicpm-32k 实跑）

固定预算 1200 token、固定 8 步轨迹，`main.py --mode demo` 一次典型结果：

| 策略 | 成功 | 主模型 tok | 字符比 | 溢出 | 摘要 tok | 人物-归属映射 |
|---|---|---:|---:|---:|---:|---|
| ① 无压缩 | ❌ 溢出 | 0 | 127.5% | 1 | 0 | — |
| ② 逐页摘要 | ✅ | 1091 | 90.5% | 0 | 3659 | 4/5 |
| ③ 合并摘要 | ✅ | 408 | **7.2%** | 0 | 1432 | **3/5** |
| ④ 上下文感知 | ✅ | 569 | 11.1% | 0 | 1027 | 2/5（还幻觉出 LeBron James） |
| ⑤ 带引用 | ✅ | 1046 | 89.3% | 0 | 4349 | **5/5**（如实写出 Pamela 两种归属） |
| ⑥ 窗口化 | ✅ | 1295 | 46.5% | 0 | 941 | **5/5** |

### 怎么解读（重点）

- **无压缩基线失败**：原文+工具标记约 1300 token > 1200 预算，触发保护——复现原书
  “无压缩在第 5 轮溢出”。
- **③ 合并摘要：字符压得最狠（7.2%），却只保住 3/5 人**。答案里 Sam/Greg/Ilya 都在，
  Elon、Pamela 被压没了。这就是原书那句“摘要更短并不自动更好”：压掉了尚未解决的信息。
- **④ 上下文感知：更夸张——把 Ilya 写成“仍是 OpenAI 首席科学家”，还编出 LeBron James**。
  关键事实被压缩丢掉后，2.5B 模型会用“看起来合理”的内容填补空白（幻觉）。
  压缩无损假设的破产，在这里看得最清楚。
- **⑤ 带引用：字符比高达 89%、摘要最贵（4349 tok），但唯一把 Pamela Vagata 的
  Pebblebed/Stripe 两种矛盾说法都写出**。这与原书核验点完全一致——
  原书发现带引用组写 Pebblebed、窗口组写 Stripe 互相矛盾；本版引用组则如实并列两者。
  **保真是要付费的**。
- **⑥ 窗口化：46.5% 字符、5/5 映射，折中最好**；代价是最近一条留全文使主模型 token
  偏高（1295）。对应原书“窗口化生成最终回复的时间最短”。
- **字符比与 token 不同向**：③字符最低(7.2%)主模型也省(408)，但摘要烧了 1432；
  ⑤字符最高(89.3%)摘要烧了 4349。若只看“压缩后字符”会严重低估真实成本。

> 教学结论：**评估压缩，必须三看——长度、成本、任务正确性；缺任一项都会得出错误结论。**

## 八、公众号要点 / 复盘

- 钩子：“把上下文压得越短越省？实验里压到 7% 那组，把人压丢了，还凭空造出个勒布朗·詹姆斯。”
- 主线：六种压缩策略同台 → 三个量要分清 → 短≠好 → 引用保真的代价 → 窗口化折中。
- 金句：“压缩的是输入，检验的是任务信息。”“摘要更短并不自动更好。”“评估压缩要三看：长度、成本、正确性。”
- 互动：“你更愿意为‘保真’多付 token，还是为‘省’承担丢信息的风险？”

## 九、与原书差异说明

| 维度 | 原书 2-10 | 本仓库轻量版 |
|---|---|---|
| 搜索 | 真实 Serper + 网页抓取 | 内置 mock 网页（固定 8 步轨迹） |
| 模型 | Kimi K3（真实 ~1M 窗口） | 本地 minicpm-32k（2.5B） |
| 预算 | 128000 token（相对 K3 收紧） | 1200 token（相对 32K 再收紧，小数据可观察） |
| 规模 | ~11 位创始人、最多 15 轮 | 5 位、8 步（保留矛盾点） |
| 主模型 token | 多轮输入+输出累计 | 仅最终回答一次调用（摘要开销单列） |
| 对照严谨性 | 各组搜索过程会漂移 | **六种策略共享同一轨迹，差异只来自压缩策略** |
| 可靠性处理 | — | 摘要/回答均加自检+重试+规则兜底（对抗 2.5B 抖动） |

尽管规模缩小，六种策略的**相对表现与核心结论与原书一致**：无压缩溢出、压缩过头丢信息、
带引用保真但更贵、窗口化折中。差异只来自压缩策略这一点，比原书更可控。
