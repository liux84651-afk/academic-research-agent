# 学术情报研究 Agent（LangGraph Hybrid Workflow & Evals）

> 面向科研调研与科技情报分析的 **「可控、可溯源、可评测」** 多源学术研究智能体。
> 结合情报学布尔检索方法论与 **Workflow 包裹 Agent（Hybrid）** 架构，完整走通 **PRD 定义 → 原型搭建 → 自动化评测（Evals）→ Bad Case 归因迭代** 闭环。
>
> **在线体验 Demo**：https://academic-research-agent-dwmv.onrender.com/ （每人每日免费体验 15 轮，支持填入自有 DeepSeek Key 解锁不限次；若闲置休眠，首次打开约需 30～50 秒自动唤醒）

---

## 一、核心亮点

* **Hybrid 混合编排（LangGraph）**：采用单智能体 ReAct 循环处理灵活的检索与综合推理，同时在输出前挂载确定性 **`verify_citations` 强制引用核查节点**——未在工具原文中出现过的 DOI 会自动拦截并打回重写（最多 2 次）。
* **定性检索与定量计算分离**：拆解 4 个正交 `@tool`——OpenAlex 布尔检索、Python 精确统计（均值/中位数/年份分布，杜绝模型口算出错）、arXiv 预印本备用检索、受限目录 Markdown 归档。
* **多轮记忆与评测隔离**：交互模式使用 `MemorySaver` + `thread_id` 支持多轮追问与对话持久化；自动化评测模式强制无状态隔离（`use_memory=False`），防止题目串台。
* **数据与 Trace 驱动的策略迭代**：内置轻量级 Trace 统计（轮次、响应延迟、Input/Output Tokens、工具参数与核查状态），真实记录 V1 → V4 量化收益；公网部署默认内置**每人每日 15 轮 + 375,000 Tokens 上限与全站熔断护栏**，支持访客填入自有 Key 解锁不限次体验。

---

## 二、系统架构（Workflow 包裹 Agent）

```mermaid
flowchart TD
    START([用户输入研究问题]) --> AGENT["agent 节点<br/>DeepSeek + 绑定 4 个 tool"]
    AGENT -->|含 tool_calls| TOOLS["tools 节点<br/>OpenAlex / Python 统计 / arXiv / 导出"]
    TOOLS -->|追加 ToolMessage 回 MessagesState| AGENT
    AGENT -->|无 tool_calls 草稿完成| VERIFY["verify_citations 强制核查节点<br/>确定性代码逐条校验 DOI"]
    VERIFY -->|发现未溯源 DOI 且未超上限| AGENT
    VERIFY -->|全部溯源通过| END([输出最终研究简报])
```

---

## 三、真实策略迭代战绩（均来自本地终端实测 Trace）

| 阶段 | 发现的 Bad Case | 策略 / 工程改造 | 量化收益 |
| :--- | :--- | :--- | :--- |
| **V1 → V2 限流止损** | 遇 OpenAlex HTTP 429 后模型盲目扩词连撞 **6 轮 / 11,036 Token / 11.62s**，且回答误报调用次数 | 工具返回结构化 `rate_limit` + `stop_retrying: true`，Prompt 严格区分 `no_results` 与 `rate_limit`；审计计数收归 Trace 代码 | 轮次 **6 → 2（↓66.7%）**<br>延迟 **11.62s → 4.73s（↓59.3%）**<br>无效 Token **11,036 → 3,336（↓69.8%）** |
| **V2 → V3 布尔降噪** | 宽查询 `search` 匹配 **540,644 篇**；裸词 `shared manufacturing` 匹配 **28,497 篇**且被 *shift-share* 污染导致统计不可用；8 词长 Query 返回 0 篇 | 改用 `title_and_abstract.search`；在 `@tool` Docstring 与 Prompt 中明确**首轮学术同义词 `OR` + 双引号短语 + 短查询规范** | 同口径（`year_from=2020`）噪声池 **28,497 → 626 篇（↓97.8%）**，定量统计恢复可用（中位数 **59.0**）并找回 145/175 引奠基文献 |
| **V3 评估器纠偏** | 首轮运行 10 题 `eval.py` 误判 6 题 FAIL（通过率 **40%**） | Error Analysis 排查发现正则黏连中文右括号 `）`、反引号 `` ` `` 与通配符 `arxiv.*` 造成评估器假阳性 | 收紧正则并跳过通配符后还原真实基线：**10/10 通过、56/56 DOI 零编造** |
| **V3.1 混合编排** | 纯 Prompt 约束长上下文下仍存在幻觉风险 | 在 LangGraph 中新增确定性 `verify_citations` 节点与自动打回重写回路 | 实现代码级引用防伪硬护栏，累计 **253/253 真实 DOI 零编造** |
| **V3 → V4 检索调优** | 80 篇核心论文组件级检索基线 71.2%，存在词形写死与限定词过窄 | 提炼通用词形/缩写解耦原则 + 新增 `search_field="title"` 开关与 `limit=15` | 80 篇核心论文召回 **71.2% → 83.8%（+12.6%）**<br>主题达标率 **60% → 90%** · 单次评测 Token **↓92.6%** |

---

## 四、10 题分层自动化评测基线（`eval/eval_report.json`）

无状态隔离模式覆盖 **L1 单步精准检索 / L2 多步定量统计 / L3 口径陷阱与否定指令 / L4 防幻觉拒答与克制调用**：

| 总体通过率 | 工具选型准确率 | DOI 真实溯源率 | 平均模型轮次 | 平均响应延迟 | 平均总 Token |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **10/10 (100.0%)** | **10/10 (100.0%)** | **10/10 (100.0%, 56/56 DOI)** | **2.3 轮** | **6.49 s** | **7,742.7** |

---

## 五、项目结构

```text
my_agent/
├── app.py                   # Streamlit 多会话极简工作台（支持最近对话、流式实时停止、15 轮公网限额、评测看板）
├── quota_guard.py           # 公网用量护栏（单访客每日 15 轮 / 375,000 Tokens 上限 + 全站每日安全熔断）
├── agent.py                 # LangGraph Hybrid 编排层（StateGraph + MemorySaver + verify_citations）
├── tools.py                 # 4 个 @tool 工具（OpenAlex 检索/统计、arXiv 备用检索、安全导出 .md）
├── main.py                  # 从零手写的原生 while ReAct + 并行 tool_calls 验证原型
├── requirements.txt         # Streamlit Community Cloud 一键部署依赖清单
├── .streamlit/config.toml   # 浅色主题与精简界面配置
├── eval/
│   ├── eval_dataset.json    # 10 道 L1~L4 分层评测集
│   ├── eval.py              # 端到端确定性自动评测脚本（工具校验 + DOI 溯源核查 + 效率统计）
│   ├── eval_report.json     # 最新端到端评测成绩单与明细
│   ├── core_papers_dataset.json      # 10 主题 × 8 篇 OpenAlex 核验核心论文基准（80 篇）
│   ├── eval_retrieval_component.py   # 4.5 组件级检索评测脚本（剥离长报告，Token ↓92.6%）
│   └── retrieval_component_report.json # 最新 V4 检索模块专项评测成绩单（83.8% 召回 / 90% 达标）
├── PRD.md                   # AI Agent 产品需求与模型策略评测文档
└── .env.example             # 环境变量配置模板（不含真实密钥）
```

---

## 六、本地快速运行

```powershell
# 1. 安装依赖（推荐使用 uv）
uv sync

# 2. 配置环境变量（填入自己的 DeepSeek 与免费 OpenAlex API Key）
Copy-Item .env.example .env

# 3. 启动 Web 交互工作台
uv run streamlit run app.py

# 4. 运行 10 题自动化评测
uv run python eval/eval.py
```

---

## 七、已知局限与 Roadmap

* **中文核心期刊覆盖有限**：OpenAlex 偏重国际英文期刊与预印本，后续计划支持上传本地知网/WoS 导出 CSV 与 PDF 全文 RAG；
* **当前核查聚焦 DOI 存在性**：后续计划叠加 CrossRef 元数据对齐与 `LLM-as-a-Judge` 论点支持度核查（对齐人工抽检）；
* **评测集持续扩充**：计划从 10 题快速回归集扩充至 30~50 题，并引入离线检索快照缓存与多模型横向对比。
