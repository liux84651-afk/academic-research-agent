# Agentic RAG（智能体式检索增强生成）研究简报（2024 年以来）

> 数据来源：OpenAlex（`title_and_abstract.search` 布尔检索），检索时间见系统 Trace。
> 统计口径说明：以下所有均值/中位数/年份分布均来自 `analyze_topic_stats` 对 OpenAlex 高引抽样样本（sample_size=25）的统计，**不是全量普查**。

---

## 一、领域体量与趋势（OpenAlex 统计）

以精确短语 `"Agentic RAG"` 检索（year_from=2024）：

| 指标 | 数值 |
|---|---|
| OpenAlex 总匹配篇数 | **831 篇** |
| 抽样篇数（高引 Top 25） | 25 篇 |
| 抽样平均引用量 | **136.8** |
| 抽样中位数引用量 | **58** |
| 年份分布（样本内） | 2024: 4 篇 / 2025: 19 篇 / 2026: 2 篇 |

**解读**：该方向呈典型的"2024 起步、2025 爆发"曲线——样本中 76% 的论文集中在 2025 年。均值（136.8）远高于中位数（58），说明分布高度右偏，少数综述与框架论文吸走了绝大部分引用，属于新兴热点领域的典型特征。

补充：以更宽的布尔式 `"Agentic RAG" OR "agentic retrieval-augmented generation" OR "agentic retrieval augmented generation"` 检索，OpenAlex 总匹配 **1079 篇**，可见术语尚未完全收敛，存在多种拼写变体。

---

## 二、主要技术路线梳理

基于检索到的文献，2024 年以来的 Agentic RAG 研究可归纳为五条主线：

### 路线 1：综述与体系化框架（Taxonomy / Survey）
把 RAG 从"静态流水线"重构为"由智能体编排的动态工作流"，按 agent 数量与协作拓扑分类（单智能体 / 多智能体 / 层级式 / 路由式）。这是本领域引用量最高的单一文献类型。

### 路线 2：自反思与迭代检索（Self-Reflective / Iterative Retrieval）
让模型自主决定"何时检索、检索什么、检索结果是否够用"，通过 critique token 或自主迭代循环替代固定的一次性检索。代表是 Self-RAG 的自反思范式，以及 Auto-RAG 的自主迭代检索。

### 路线 3：多智能体协作 RAG（Multi-Agent RAG）
将检索、过滤、推理、验证拆分为多个专职 agent 协同完成，解决单 agent 在异构数据与复杂查询上的能力瓶颈。代表包括 MAIN-RAG（多智能体过滤）、MA-RAG（协作式思维链）、HM-RAG（层级式多模态）。

### 路线 4：推理模型 + 智能体搜索（Agentic Search / Deep Research）
把长链推理模型（LRM）与主动搜索工具耦合，在推理链中插入检索动作以缓解"知识不足"导致的推理不确定性；进一步演化为端到端的 deep research agent，并用强化学习（过程奖励 vs 结果奖励）训练检索策略。

### 路线 5：图结构与记忆增强（Graph / Memory-Augmented）
用知识图谱或时序知识图谱作为 agent 的长期记忆与检索底座，支撑多跳推理与跨会话一致性。

---

## 三、核心必读论文（共 8 篇，严格不超过 8 篇）

### 【综述类 · 2 篇】

**1. Agentic Retrieval-Augmented Generation: A Survey on Agentic RAG**
- 年份：2025 ｜ 引用量：813 ｜ 来源：arXiv
- DOI: https://doi.org/10.48550/arxiv.2501.09136
- 定位：本方向**引用量最高的专门综述**，系统给出 Agentic RAG 的分类体系（单智能体、多智能体、层级式、纠正式、自适应式等），是入门必读的第一篇。

**2. A Systematic Review of Key Retrieval-Augmented Generation (RAG) Systems: Progress, Gaps, and Future Directions**
- 年份：2025 ｜ 引用量：216 ｜ 来源：arXiv
- DOI: https://doi.org/10.48550/arxiv.2507.18910
- 定位：把 RAG 作为整体系统做系统性回顾，梳理进展、缺口与未来方向，可与第 1 篇互补（一篇聚焦 agentic，一篇聚焦 RAG 系统全局）。

### 【自反思 / 迭代检索路线 · 2 篇】

**3. Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection**
- 年份：2024 ｜ 引用量：4202 ｜ 来源：ICLR
- DOI: https://doi.org/10.48550/arxiv.2310.11511
- 定位：**全领域引用量最高的奠基性工作**（4202 次），提出用 reflection token 让模型自我决定检索时机并自我评判生成质量，是"自适应检索"路线的源头。

**4. Auto-RAG: Autonomous Retrieval-Augmented Generation for Large Language Models**
- 年份：2024 ｜ 引用量：126 ｜ 来源：arXiv
- DOI: https://doi.org/10.48550/arxiv.2411.19443
- 定位：把迭代检索从"few-shot 提示"推进到**自主决策**，模型自行规划多轮查询，是迭代检索路线在 2024 年的代表性进展。

### 【多智能体协作路线 · 2 篇】

**5. MAIN-RAG: Multi-Agent Filtering Retrieval-Augmented Generation**
- 年份：2025 ｜ 引用量：180 ｜ 来源：ACL 2025
- DOI: https://doi.org/10.18653/v1/2025.acl-long.131
- 定位：用多智能体协同做**检索结果过滤**，直接针对 RAG 的噪声文档问题，是"多 agent + 过滤"子路线的代表作。

**6. MA-RAG: Multi-Agent Retrieval-Augmented Generation via Collaborative Chain-of-Thought Reasoning**
- 年份：2025 ｜ 引用量：113 ｜ 来源：arXiv
- DOI: https://doi.org/10.48550/arxiv.2505.20096
- 定位：把 RAG 拆解为多个专职 agent 的**协作式思维链**流程，无需端到端微调即可处理复杂信息检索任务，代表"协作推理"子路线。

### 【推理模型 + 智能体搜索路线 · 1 篇】

**7. Search-o1: Agentic Search-Enhanced Large Reasoning Models**
- 年份：2025 ｜ 引用量：838 ｜ 来源：EMNLP 2025
- DOI: https://doi.org/10.18653/v1/2025.emnlp-main.276
- 定位：本方向**引用量第二高**的论文（838 次）。针对长链推理模型"知识不足"问题，在推理过程中插入 agentic 检索动作，是"LRM + 搜索"路线的标志性工作。

### 【强化学习训练检索策略路线 · 1 篇】

**8. Process vs. Outcome Reward: Which is Better for Agentic RAG Reinforcement Learning**
- 年份：2025 ｜ 引用量：98 ｜ 来源：NeurIPS 2025
- DOI: https://doi.org/10.52202/085713-1965
- 定位：直面 Agentic RAG 的**训练信号设计**问题，系统比较过程奖励与结果奖励对多轮检索策略学习的影响，是 RL 训练路线的关键参考。

---

## 四、阅读建议（路线 → 论文映射）

| 技术路线 | 对应必读论文 |
|---|---|
| 综述与分类体系 | #1、#2 |
| 自反思 / 迭代检索 | #3、#4 |
| 多智能体协作 | #5、#6 |
| 推理模型 + 智能体搜索 | #7 |
| RL 训练检索策略 | #8 |

**建议阅读顺序**：#1（建立分类框架）→ #3（理解自适应检索的思想源头）→ #7（理解推理模型时代的 agentic search）→ #5/#6（多智能体协作）→ #8（训练方法）→ #2（回到 RAG 系统全局视角）。

---

## 五、诚实边界与检索局限

1. **术语尚未收敛**：OpenAlex 中 `"Agentic RAG"` 精确短语仅命中 831 篇，而加入拼写变体后升至 1079 篇，说明该领域命名仍在演化，任何单一检索式都会漏召回。
2. **高引榜存在"污染"**：`"Agentic RAG"` 高引 Top 5 中出现了 *AgentPoison*（896 次，LLM agent 记忆投毒攻击）与 *AI Hiring with LLMs*（124 次，简历筛选多智能体框架）等**并非 Agentic RAG 核心工作**的论文——它们只是摘要中提及了相关术语。本简报已人工剔除，未纳入 8 篇必读清单。
3. **预印本占比高**：8 篇中有 4 篇为 arXiv 预印本（#1、#2、#4、#6），引用量统计对预印本存在滞后与口径差异，引用量数字应视为**趋势参考而非精确排名**。
4. **图/记忆增强路线未入选**：检索到的图结构相关工作（如 HippoRAG、Zep、KG-RAG）虽引用量可观，但更偏向"agent 长期记忆"而非严格意义的 Agentic RAG 检索编排，受 8 篇上限约束未纳入，如需可单独调研。
5. **统计口径**：第一节的均值 136.8 / 中位数 58 基于 OpenAlex 高引 Top 25 抽样，**不代表 831 篇全量的真实分布**（全量均值必然显著更低）。
