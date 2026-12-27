"""
学术情报研究 Agent —— LangGraph 混合编排层 (agent.py)

「Workflow 包裹 Agent（Hybrid）」图结构：
    START -> agent(大模型决策) --[有 tool_calls]--> tools(执行工具) -> agent
                               --[无 tool_calls]--> verify_citations(强制引用核查节点)
                                                       --[发现假 DOI 且未超重试上限]--> agent(打回重写)
                                                       --[全部溯源通过]--> END

既可命令行运行（uv run python agent.py）或网页运行（uv run streamlit run app.py），
也可被评测脚本 eval/eval.py import 调用做无状态隔离批量评测！
"""

from __future__ import annotations

import os
import re
import time
import uuid
from datetime import date
from typing import Any

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from tools import ALL_TOOLS

load_dotenv()

# 匹配合法 ASCII DOI 格式，自动避开中文标点、反引号与通配符 *
DOI_PATTERN = re.compile(r"10\.\d{4,9}/[A-Za-z0-9._;()/:+-]+")


def extract_dois(text: str) -> list[str]:
    """从文本中提取并标准化所有 DOI（自动过滤如 10.48550/arxiv.* 的通配符示例）。"""
    found: set[str] = set()
    for match in DOI_PATTERN.finditer(text):
        if text[match.end():].startswith("*"):
            continue
        cleaned = match.group(0).lower().rstrip(".,;:)]}>\"'`。")
        if len(cleaned) > 10:
            found.add(cleaned)
    return sorted(found)


def check_citations_against_messages(answer: str, messages: list[Any]) -> dict[str, Any]:
    """将回答中出现的所有 DOI 与会话历史中的全部 ToolMessage 原文逐一核验。"""
    answer_dois = extract_dois(answer)
    tool_corpus = "\n".join(str(m.content) for m in messages if isinstance(m, ToolMessage)).lower()
    ungrounded = [d for d in answer_dois if d not in tool_corpus]
    return {
        "answer_dois": answer_dois,
        "ungrounded_dois": ungrounded,
        "passed": len(ungrounded) == 0,
    }

SYSTEM_PROMPT = """<role>
你是严谨的科学计量学与学术情报研究助手，擅长通过多源学术检索与定量统计，撰写可溯源、兼顾经典脉络与前沿动态的研究简报。
</role>

<workflow_principles>
1. 先查后答：涉及具体论文、趋势或引用量时，先调用工具获取真实数据；纯概念科普或用户要求“不要查论文”时直接作答，不调用工具。
2. 意图判断与多义词消歧：先判断目标是“综合文献报告”“仅查高引经典”“定量统计”还是“概念问答”。遇跨学科多义中文词（如“在线学习”可指教育学 e-learning 或机器学习 online machine learning），结合语境锁定主方向或并行兼顾主流含义，并在开头说明界定口径。
3. 按需写文件：仅当用户明确要求保存/导出时调用 `save_research_brief`。
</workflow_principles>

<retrieval_strategy>
工具参数规范以工具定义为准，此处聚焦高信噪比检索策略：
1. 英文扩展与短查询拆解（OpenAlex 空格按严格 AND 匹配，堆词极易漏检）：
   - 将中文主题转为学界标准英文短语并用大写 `OR` 连接同义词（如 `"shared manufacturing" OR "shared factory"`）；缩写与全称成对并列（`("LLM" OR "large language model")`），动作/状态词保留灵活词形（`detect OR detection`）。
   - 首轮拆成 **3~6 条互补短查询**并行调用，主干查询保持干净，不硬绑过窄限定词，也不混入 `"AI"` 等过宽上位词；专有词若被摘要噪声挤占，可改用 `search_field="title"`。
2. 默认「经典 + 近年高质新作」双轨并行（既避免老高引碾压近 1~2 年新作，也避免纯按时间倒序捞回 0 引水文）：
   - **常规文献报告 / 综述 / 研究进展调研**（即使用户未提“最新”）：默认并行两条轨道——① **经典主线**：从领域起点或较长周期起用 `sort_by="citations"`（核心查询 `limit=15`）补齐奠基作与权威综述；② **近 1~2 年高质新作**：额外补 1~2 条查询，将 `year_from` 设为 `<runtime_context>` 给出的近年起点，配合 `sort_by="citations"`（若细分方向极新、引用尚未拉开则用 `sort_by="relevance"`）；即使主题包含多个子维度，也要至少预留 1 条查询给本轨道，避免全周期子维度占满名额。
   - **例外**：用户明确只查“历史最高引 / 经典奠基作”时集中用轨道①；仅当用户明确要求“按发表时间倒序 / 最近刚发论文或 arXiv 预印本”时，才额外调用 `sort_by="date"` 或 `search_arxiv_papers`。
3. 定量统计用代码工具：涉及发文总量、年份分布、均值/中位数对比时，调用 `analyze_topic_stats` 精确计算。
</retrieval_strategy>

<error_handling>
依据工具返回的 `error_type` 与 `stop_retrying` 分支处理（防止限流空转浪费 Token）：
- `no_results`（`stop_retrying: false`）：检索式过窄，放宽年份、扩展同义词 `OR` 或切换 `search_field` 重搜（最多 1~2 次）。
- `rate_limit` 或 `stop_retrying: true`：立即停止再调 OpenAlex；AI/CS 主题可降级调 1 次 `search_arxiv_papers` 并声明“OpenAlex 限流暂不可用，总量与引用数缺失”。
- 降级也失败或仅需精确引用统计时，立即停止并如实告知。
</error_handling>

<grounding_and_output>
下游确定性节点 `verify_citations` 会将回答中的每条 DOI 与工具原文逐字核验，未命中将拦截重写：
1. 严格溯源：每提一篇论文须标明工具返回的真实标题、年份及 DOI/链接，绝不凭记忆补全或修改 DOI。
2. 诚实边界：命中 0 篇、结果以噪音为主或证据不足时，明确说明“当前检索未找到足够证据”。
3. 口径透明：引用 `analyze_topic_stats` 时须给出匹配总篇数，并说明均值/中位数来自“OpenAlex 高引抽样样本”（会高估全量均值）。
4. 结构清晰：简报区分「经典奠基」与「近 1~2 年代表新作」；正文不汇报工具调用次数、耗时或 Token（界面 Trace 已展示）。
</grounding_and_output>

<examples>
<example name="常规文献报告（默认双轨）">
用户：帮我调研 GraphRAG 的研究现状，出一份文献报告。
策略：并行 3 条——
1. `search_openalex_papers(query='"GraphRAG" OR "graph retrieval-augmented generation"', year_from=2023, limit=15, sort_by="citations")`（全周期经典高引）
2. `search_openalex_papers(query='"knowledge graph" ("retrieval-augmented generation" OR "RAG")', year_from=2023, limit=15, sort_by="citations")`（同义扩展补召回）
3. `search_openalex_papers(query='"GraphRAG" OR "graph retrieval-augmented generation"', year_from=2025, limit=12, sort_by="citations")`（`year_from` 按 `<runtime_context>` 给出的近年起点取值，抓近 1~2 年高质新作；极新主题可改用 `sort_by="relevance"`）
</example>
<example name="纯概念问答（克制直答）">
用户：用 3 句话通俗解释 RAG 和传统搜索引擎的区别，不要查论文。
策略：不调用任何工具，直接用 3 句简洁中文作答。
</example>
</examples>
"""


def format_runtime_system_prompt(base_prompt: str = SYSTEM_PROMPT) -> str:
    """拼接静态系统提示词与尾部动态上下文（利好 KV-Cache 前缀缓存，并用代码确定性计算近 1~2 年起点）。"""
    today = date.today()
    recent_year_from = today.year - 1
    return (
        f"{base_prompt}\n\n"
        f"<runtime_context>\n"
        f"当前真实日期：{today.isoformat()}；近 1~2 年高质新作轨道请使用 year_from={recent_year_from}\n"
        f"</runtime_context>"
    )


def build_agent(
    model_name: str = "deepseek-chat",
    base_url: str = "https://api.deepseek.com",
    api_key: str | None = None,
    temperature: float = 0.2,
    system_prompt: str = SYSTEM_PROMPT,
    use_memory: bool = False,
    max_verify_retries: int = 2,
):
    """构建并编译 LangGraph 学术研究 Agent（含强制引用核查 Workflow 节点）。

    支持灵活传入不同 model_name / base_url / api_key / system_prompt，
    方便后续做多模型横测（DeepSeek vs Qwen vs Gemini 等）与 Prompt AB 对比实验！
    """
    resolved_key = api_key or os.getenv("DEEPSEEK_API_KEY")
    if not resolved_key:
        raise ValueError("未检测到 API Key，请检查 .env 中的 DEEPSEEK_API_KEY 或显式传入 api_key。")

    # 1. 初始化大模型，并用 .bind_tools() 自动把 @tool 函数说明书绑定上去
    llm = ChatOpenAI(
        model=model_name,
        api_key=resolved_key,
        base_url=base_url,
        temperature=temperature,
    )
    llm_with_tools = llm.bind_tools(ALL_TOOLS)

    # 2. 定义「大脑节点」：静态 Prompt 置前（利好 KV-Cache 前缀缓存），动态日期与近年起点独立置于尾部 <runtime_context>
    def agent_node(state: MessagesState) -> dict[str, Any]:
        dated_prompt = format_runtime_system_prompt(system_prompt)
        messages = [SystemMessage(content=dated_prompt)] + state["messages"]
        response = llm_with_tools.invoke(messages)
        return {"messages": [response]}

    # 3. 定义「工具节点」：自动执行模型申请的全部 tool_calls
    tool_node = ToolNode(ALL_TOOLS)

    # 4. 定义「强制引用核查节点」（Workflow 确定性代码护栏！）
    #    每当模型准备输出最终答案时，必定先过这一关：逐条核验 DOI 是否真实出现在 ToolMessage 中。
    def verify_citations_node(state: MessagesState) -> dict[str, Any]:
        messages = state["messages"]
        if not messages or not isinstance(messages[-1], AIMessage):
            return {}

        draft_answer = str(messages[-1].content or "")
        check = check_citations_against_messages(draft_answer, messages)
        if check["passed"]:
            return {}

        # 统计当前这一轮用户提问之后，已经触发过几次打回重写（多轮记忆下自动按轮清零）
        retries_in_turn = 0
        for m in reversed(messages[:-1]):
            if isinstance(m, HumanMessage):
                if m.additional_kwargs.get("internal_verify"):
                    retries_in_turn += 1
                else:
                    break

        if retries_in_turn >= max_verify_retries:
            return {}

        bad_list = "、".join(check["ungrounded_dois"])
        feedback = (
            f"【系统强制引用核查未通过（第 {retries_in_turn + 1} 次拦截）】\n"
            f"检测到你刚才的草稿中出现了以下未在本会话工具返回结果中出现过的 DOI：{bad_list}。\n"
            "请立即重写回答：\n"
            "1. 严禁凭记忆编造或修改 DOI；删除上述未核实 DOI，或仅保留工具明确返回过的真实文献与 DOI；\n"
            "2. 若确有必要补查真实文献，请调用工具检索后再答；若无真实证据请诚实说明。"
        )
        return {
            "messages": [
                HumanMessage(
                    content=feedback,
                    additional_kwargs={
                        "internal_verify": True,
                        "ungrounded_dois": check["ungrounded_dois"],
                    },
                )
            ]
        }

    # 5. 条件边：核查节点跑完后，看最后一条是不是系统打回消息；是 -> 打回 agent 重写，否 -> END
    def route_after_verify(state: MessagesState) -> str:
        last_msg = state["messages"][-1] if state["messages"] else None
        if isinstance(last_msg, HumanMessage) and last_msg.additional_kwargs.get("internal_verify"):
            return "agent"
        return END

    # 6. 用 StateGraph 拼装「Workflow 包裹 Agent」混合流程图！
    graph = StateGraph(MessagesState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tool_node)
    graph.add_node("verify_citations", verify_citations_node)

    graph.add_edge(START, "agent")
    # 有 tool_calls -> 去 "tools"；没有 tool_calls -> 强制进入 "verify_citations" 核查！
    graph.add_conditional_edges(
        "agent",
        tools_condition,
        {"tools": "tools", END: "verify_citations"},
    )
    graph.add_edge("tools", "agent")
    graph.add_conditional_edges(
        "verify_citations",
        route_after_verify,
        {"agent": "agent", END: END},
    )

    if use_memory:
        return graph.compile(checkpointer=MemorySaver())
    return graph.compile()


def _summarize_trace(
    turn_messages: list[Any],
    all_messages: list[Any] | None = None,
) -> dict[str, Any]:
    """从本轮消息列表中提取轮次、Token、工具调用轨迹与强制引用核查结果（Trace）。"""
    tool_trace: list[dict[str, Any]] = []
    step_count = 0
    input_tokens = 0
    output_tokens = 0
    verify_rewrites = 0
    intercepted_dois: list[str] = []

    for msg in turn_messages:
        if isinstance(msg, AIMessage):
            step_count += 1
            usage = msg.usage_metadata or {}
            input_tokens += int(usage.get("input_tokens", 0))
            output_tokens += int(usage.get("output_tokens", 0))
            if msg.tool_calls:
                for tc in msg.tool_calls:
                    tool_trace.append(
                        {
                            "name": tc["name"],
                            "args": tc["args"],
                            "id": tc.get("id", ""),
                        }
                    )
        elif isinstance(msg, ToolMessage):
            content_str = str(msg.content)
            preview = content_str if len(content_str) <= 180 else content_str[:180] + "..."
            for item in tool_trace:
                if item.get("id") == msg.tool_call_id and "result_preview" not in item:
                    item["result_preview"] = preview
                    break
        elif isinstance(msg, HumanMessage) and msg.additional_kwargs.get("internal_verify"):
            verify_rewrites += 1
            intercepted_dois.extend(msg.additional_kwargs.get("ungrounded_dois", []))

    final_answer = str(turn_messages[-1].content) if turn_messages else ""
    citation_check = check_citations_against_messages(
        final_answer,
        all_messages if all_messages is not None else turn_messages,
    )

    return {
        "step_count": step_count,
        "tool_calls": tool_trace,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "verify_rewrites": verify_rewrites,
        "intercepted_dois": sorted(set(intercepted_dois)),
        "verified_dois": citation_check["answer_dois"],
        "ungrounded_dois": citation_check["ungrounded_dois"],
        "citation_verified": citation_check["passed"],
    }


def _print_trace(model_name: str, latency_sec: float, trace: dict[str, Any]) -> None:
    """统一打印单轮 Trace 与引用核查状态。"""
    doi_count = len(trace.get("verified_dois", []))
    verify_status = (
        f"通过({doi_count}条DOI)"
        if trace.get("citation_verified", True)
        else f"仍有未溯源DOI({len(trace.get('ungrounded_dois', []))}条)"
    )
    if trace.get("verify_rewrites", 0) > 0:
        verify_status += f" [拦截重写{trace['verify_rewrites']}次]"

    print(
        f"\n[Trace] 模型={model_name} | 轮次={trace['step_count']} | 耗时={latency_sec}s | "
        f"Tokens={trace['input_tokens']}+{trace['output_tokens']}={trace['total_tokens']} | "
        f"引用核查={verify_status}"
    )
    for idx, tc in enumerate(trace["tool_calls"], start=1):
        print(f"  工具#{idx}: {tc['name']}({tc['args']})")


def run_query(
    question: str,
    model_name: str = "deepseek-chat",
    base_url: str = "https://api.deepseek.com",
    api_key: str | None = None,
    system_prompt: str = SYSTEM_PROMPT,
    recursion_limit: int = 16,
    verbose: bool = True,
) -> dict[str, Any]:
    """执行一次完整的 Agent 查询（无状态隔离），并返回结构化结果 + 评测轨迹（Trace）。"""
    app = build_agent(
        model_name=model_name,
        base_url=base_url,
        api_key=api_key,
        system_prompt=system_prompt,
    )

    t0 = time.perf_counter()
    final_state = app.invoke(
        {"messages": [HumanMessage(content=question)]},
        config={"recursion_limit": recursion_limit},
    )
    latency_sec = round(time.perf_counter() - t0, 2)

    all_messages = final_state["messages"]
    trace = _summarize_trace(all_messages, all_messages=all_messages)
    final_answer = str(all_messages[-1].content) if all_messages else ""

    if verbose:
        _print_trace(model_name, latency_sec, trace)

    return {
        "question": question,
        "model": model_name,
        "answer": final_answer,
        "latency_sec": latency_sec,
        **trace,
    }


def main() -> None:
    print("=" * 64)
    print("学术情报研究 Agent V3 (LangGraph Hybrid + 强制引用核查 + OpenAlex)")
    print("输入研究问题开始体验（输入 /new 新建会话，输入 exit 退出）")
    print("=" * 64)

    app = build_agent(use_memory=True)
    thread_id = "session_1"

    while True:
        question = input("\n你: ").strip()
        if not question:
            continue
        if question.lower() in ("exit", "quit"):
            print("再见！")
            break
        if question.lower() in ("/new", "reset"):
            thread_id = f"session_{uuid.uuid4().hex[:8]}"
            print(f"已新建会话（{thread_id}），上下文记忆已清空。")
            continue

        config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 16}
        prev_snapshot = app.get_state(config)
        prev_len = len(prev_snapshot.values.get("messages", [])) if prev_snapshot.values else 0

        t0 = time.perf_counter()
        final_state = app.invoke({"messages": [HumanMessage(content=question)]}, config=config)
        latency_sec = round(time.perf_counter() - t0, 2)

        all_messages = final_state["messages"]
        turn_messages = all_messages[prev_len:]
        trace = _summarize_trace(turn_messages, all_messages=all_messages)
        _print_trace("deepseek-chat", latency_sec, trace)
        print(f"\nAgent:\n{all_messages[-1].content}")


if __name__ == "__main__":
    main()
