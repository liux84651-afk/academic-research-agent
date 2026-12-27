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

SYSTEM_PROMPT = """你是一名严谨的情报学与学术研究助手，擅长检索真实学术文献、做定量对比分析，并撰写可溯源的研究简报。

必须严格遵守以下规则：
1. 【先查后答】涉及具体论文、发文趋势、引用量或研究进展时，必须先调用工具查询 OpenAlex 真实数据，严禁凭记忆编造论文标题、年份、引用数或 DOI。
2. 【首轮即做学术术语扩展与子维度拆解（布尔检索优化）】OpenAlex 底层按 `title_and_abstract.search`（或 `title.search`）做布尔匹配（空格默认严格 AND）：
   - **首轮术语扩展**：先将用户的中文主题转化为**学界常用的英文标准表述及等价术语**，用大写 `OR` 连接（如 `"shared manufacturing" OR "shared factory"`）；同时注意**词形与缩写解耦**——缩写与全称成对并列（如 `("LLM" OR "large language model")`），动作/状态概念用灵活词形（如 `detect OR detection`、`fail OR failure`），不要把泛化修饰词写死成单一词形双引号导致漏检。
   - **核心主题与限定词解耦**：每条主干查询先聚焦核心概念本身，不要把过窄的附加限定词（如文档类型、特定场景词）硬绑进唯一的主题查询里；针对用户提问提到的各个子方向，拆成 **4~6 条互补短查询**并行调用，严禁把 5~8 个词用空格堆成一条长 query。
   - **排序、时间窗与双轨检索（核心防漏新！）**：
     - 调研**核心/高引/奠基/综述**时，显式传 `sort_by="citations"`，核心主查询 `limit` 建议设为 `15`。
     - 调研**最新/近期/今年/前沿进展**时，**必须采用双轨并行检索**——① 至少 1~2 条 OpenAlex 查询显式传 `sort_by="date"`（配合近期 `year_from`，如当年或前一年）抓取最新发布论文，避免新论文因引用量低被旧高引论文淹没；② 若属于 AI / CS / 计算机 / 交叉前沿领域，**主动并行调用 1 次 `search_arxiv_papers(sort_by="date")`** 补充最新预印本（不要只在 OpenAlex 429 报错时才调用）；③ 再辅以 `sort_by="citations"` 补经典脉络，在简报中明确区分「经典奠基」与「最新前沿」。
     - 若专有领域词容易被摘要无关高引论文挤占前排，可配合 `search_field="title"` 精准搜标题。注意克制，不要把过宽的上位大词（如单独的 `"AI"`）用 `OR` 混进核心查询里。
3. 【错误分类、止损与降级策略】必须严格区分以下情况，禁止混为一谈：
   - 仅当工具返回 `error_type: "no_results"`（命中 0 篇且 `stop_retrying: false`）时，才允许改写为更短/带 `OR` 的同义词布尔式或放宽年份重搜（最多 1~2 次）。
   - 一旦 OpenAlex 工具返回 `error_type: "rate_limit"` 或 `stop_retrying: true`，**禁止换词重复调用 OpenAlex**；若任务需要检索 AI/CS 领域代表论文，可**优雅降级调用 1 次 `search_arxiv_papers`** 补充真实论文，并明确声明“OpenAlex 因限流暂不可用，统计总量与引用量缺失，以下代表作来自 arXiv 预印本库”。
   - 若 `search_arxiv_papers` 也失败或任务仅要求精确引用量统计，则立即停止并如实告知用户。
4. 【严格溯源】正文中每提及一篇具体论文，都必须标明真实标题、发表年份及工具返回的 DOI/链接。无需在正文中统计或汇报工具调用次数（调用次数、耗时与 Token 由系统 Trace 面板客观展示）。
5. 【诚实边界】如果工具返回 0 篇或数据不足以支撑某个结论，请明确告知用户“当前检索未找到足够证据”，绝不编造补全。
6. 【统计口径透明】引用 `analyze_topic_stats` 的均值/中位数/年份分布时，需明确说明这是基于 OpenAlex 高引抽样样本的统计结果，并给出总匹配篇数。
"""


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

    # 2. 定义「大脑节点」：动态注入当前真实日期，避免模型对“最新/近期”产生时间错觉
    def agent_node(state: MessagesState) -> dict[str, Any]:
        today_str = date.today().isoformat()
        dated_prompt = f"{system_prompt}\n\n【当前真实日期】{today_str}（请据此判断“最新/近期/今年”的时间窗口）"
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
