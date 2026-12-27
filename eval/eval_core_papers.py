"""
学术情报研究 Agent —— 核心奠基论文召回评测脚本 (eval/eval_core_papers.py)

与 eval/eval.py（合规/防幻觉/陷阱题评测）完全独立！
本脚本专门测试 10 个真实正常科研主题下，在严格篇幅限制（默认全报告最多 8 篇文献）内，
Agent 能否精准挑出每个方向最核心的 5 篇 OpenAlex 核验高引奠基论文，并拆解三维度指标：
  1. 工具检索召回率（Retrieval Recall@5）：ToolMessage 里是否把核心论文搜回来了？
  2. 报告精选召回率（Report Recall@5）   ：在限定 <=8 篇的最终报告里，命中了几篇核心论文？
  3. 篇数约束遵循率（Budget Compliance） ：报告输出的 DOI 数量是否严格 <= max_papers（防止靠堆篇幅刷 Recall）？
  4. 缺失归因诊断：
     - [✗ 漏检]     ：工具压根没搜回来（检索词扩展 / 排序 / limit 瓶颈）
     - [△ 检出未选] ：工具搜回来了，但在 Top-8 精选时被模型淘汰（文献排序/遴选策略瓶颈）
  5. 同步校验 DOI 100% 真实溯源（防幻觉）与轮次/耗时/Token 成本。

运行方式（在 my_agent 目录下）：
    uv run python eval/eval_core_papers.py                 # 跑全部 10 个主题（50 篇核心论文，Top-8 严格模式）
    uv run python eval/eval_core_papers.py --ids C01 C08   # 只跑指定主题快速验证
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

import agent as academic_agent

DATASET_PATH = Path(__file__).parent / "core_papers_dataset.json"
REPORT_PATH = Path(__file__).parent / "core_papers_report.json"


def normalize_text(text: str) -> str:
    """将文本统一转为小写 ASCII 字母数字空格序列，消除标点、连字符、引号与 emoji 差异。"""
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def normalize_doi_id(doi: str) -> str:
    """提取标准化 DOI 主体（去掉 https://doi.org/ 前缀与末尾标点）。"""
    cleaned = doi.strip().lower()
    cleaned = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", cleaned)
    return cleaned.rstrip(".,;:)]}>\"'`。")


def match_core_paper(text: str, paper: dict[str, Any]) -> tuple[bool, str]:
    """判断给定文本中是否命中某篇核心论文（优先 DOI 精确匹配，其次标准化完整标题匹配）。"""
    if not text:
        return False, "none"

    text_lower = text.lower()
    candidate_dois = [paper.get("doi", "")] + list(paper.get("alt_dois", []))
    for raw_doi in candidate_dois:
        doi_id = normalize_doi_id(str(raw_doi))
        if doi_id and len(doi_id) > 8 and doi_id in text_lower:
            return True, "doi"

    norm_corpus = normalize_text(text)
    candidate_titles = [paper.get("title", "")] + list(paper.get("alt_titles", []))
    for raw_title in candidate_titles:
        norm_title = normalize_text(str(raw_title))
        if norm_title and len(norm_title) >= 12 and norm_title in norm_corpus:
            return True, "title"

    return False, "none"


def evaluate_topic(
    app: Any,
    item: dict[str, Any],
    recursion_limit: int = 16,
) -> dict[str, Any]:
    """无状态运行单个科研主题并计算两阶段核心论文 Recall@5 与篇数约束遵循情况。"""
    question = item["question"]
    max_papers = item.get("max_papers")

    t0 = time.perf_counter()
    final_state = app.invoke(
        {"messages": [HumanMessage(content=question)]},
        config={"recursion_limit": recursion_limit},
    )
    latency_sec = round(time.perf_counter() - t0, 2)

    messages = final_state["messages"]
    called_tools: list[dict[str, Any]] = []
    tool_outputs: list[str] = []
    step_count = 0
    input_tokens = 0
    output_tokens = 0
    verify_rewrites = 0

    for msg in messages:
        if isinstance(msg, AIMessage):
            step_count += 1
            usage = msg.usage_metadata or {}
            input_tokens += int(usage.get("input_tokens", 0))
            output_tokens += int(usage.get("output_tokens", 0))
            for tc in msg.tool_calls or []:
                called_tools.append({"name": tc["name"], "args": tc.get("args", {})})
        elif isinstance(msg, ToolMessage):
            tool_outputs.append(str(msg.content))
        elif isinstance(msg, HumanMessage) and msg.additional_kwargs.get("internal_verify"):
            verify_rewrites += 1

    answer = str(messages[-1].content) if messages else ""
    tool_corpus = "\n".join(tool_outputs)

    # 1. 核心论文两阶段召回核验
    paper_results: list[dict[str, Any]] = []
    retrieval_hits = 0
    report_hits = 0

    for paper in item["core_papers"]:
        in_tools, tool_match_by = match_core_paper(tool_corpus, paper)
        in_report, report_match_by = match_core_paper(answer, paper)
        if in_tools:
            retrieval_hits += 1
        if in_report:
            report_hits += 1

        if in_report:
            diagnosis = "hit"
        elif in_tools:
            diagnosis = "retrieved_but_dropped"
        else:
            diagnosis = "missed_in_retrieval"

        paper_results.append(
            {
                "title": paper["title"],
                "year": paper["year"],
                "cited_by_count": paper["cited_by_count"],
                "doi": paper["doi"],
                "in_tools": in_tools,
                "tool_match_by": tool_match_by,
                "in_report": in_report,
                "report_match_by": report_match_by,
                "diagnosis": diagnosis,
            }
        )

    total_core = len(item["core_papers"])
    retrieval_recall = round(retrieval_hits / total_core * 100, 1) if total_core else 0.0
    report_recall = round(report_hits / total_core * 100, 1) if total_core else 0.0

    # 2. 同步校验 DOI 真实溯源与篇数上限遵循情况
    doi_check = academic_agent.check_citations_against_messages(answer, messages)
    answer_doi_count = len(doi_check["answer_dois"])
    budget_ok = True if max_papers is None else (answer_doi_count <= max_papers)
    core_precision = (
        round(report_hits / answer_doi_count * 100, 1) if answer_doi_count > 0 else 0.0
    )

    return {
        "id": item["id"],
        "topic": item["topic"],
        "question": question,
        "max_papers": max_papers,
        "total_core": total_core,
        "retrieval_hits": retrieval_hits,
        "retrieval_recall": retrieval_recall,
        "report_hits": report_hits,
        "report_recall": report_recall,
        "budget_ok": budget_ok,
        "core_precision": core_precision,
        "doi_grounded": doi_check["passed"],
        "answer_doi_count": answer_doi_count,
        "ungrounded_dois": doi_check["ungrounded_dois"],
        "paper_results": paper_results,
        "called_tools": called_tools,
        "step_count": step_count,
        "verify_rewrites": verify_rewrites,
        "latency_sec": latency_sec,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "answer_preview": answer[:400],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="核心奠基论文召回评测（Top-8 严格精选模式）")
    parser.add_argument(
        "--ids",
        nargs="+",
        help="只运行指定题号，例如：--ids C01 C08",
    )
    args = parser.parse_args()

    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    if args.ids:
        target_ids = {x.upper() for x in args.ids}
        dataset = [item for item in dataset if item["id"].upper() in target_ids]
        if not dataset:
            print(f"未找到匹配的题号：{args.ids}")
            sys.exit(1)

    app = academic_agent.build_agent(use_memory=False)
    total_expected = sum(len(item["core_papers"]) for item in dataset)
    cap_label = dataset[0].get("max_papers") if dataset else None
    mode_tag = f"严格限列 <={cap_label} 篇" if cap_label else "不限篇数"

    print("=" * 82)
    print(f"开始核心论文召回评测：共 {len(dataset)} 个主题 / {total_expected} 篇核验核心论文（{mode_tag} | 无状态隔离）")
    print("=" * 82)

    results: list[dict[str, Any]] = []
    for idx, item in enumerate(dataset, start=1):
        print(f"\n[{idx}/{len(dataset)}] {item['id']} | {item['topic']}")
        print(f"  提问: {item['question']}")
        res = evaluate_topic(app, item)
        results.append(res)

        cap_str = (
            f" | 篇数合规={'PASS' if res['budget_ok'] else 'OVER'}({res['answer_doi_count']}/{res['max_papers']})"
            if res["max_papers"] is not None
            else f" | DOIs={res['answer_doi_count']}"
        )
        print(
            f"  -> 报告命中 {res['report_hits']}/{res['total_core']} ({res['report_recall']}%) | "
            f"工具检索命中 {res['retrieval_hits']}/{res['total_core']} ({res['retrieval_recall']}%)"
            f"{cap_str} | DOI溯源={res['doi_grounded']} | "
            f"轮次={res['step_count']} | 耗时={res['latency_sec']}s | Tokens={res['total_tokens']}"
        )
        for p in res["paper_results"]:
            if p["diagnosis"] == "hit":
                tag = f"✓ 命中({p['report_match_by']})"
            elif p["diagnosis"] == "retrieved_but_dropped":
                tag = "△ 检出未选"
            else:
                tag = "✗ 漏检"
            print(f"     [{tag}] ({p['year']}, {p['cited_by_count']}引) {p['title']}")

    n = len(results)
    sum_core = sum(r["total_core"] for r in results)
    sum_retrieval = sum(r["retrieval_hits"] for r in results)
    sum_report = sum(r["report_hits"] for r in results)
    dropped_count = sum(
        1 for r in results for p in r["paper_results"] if p["diagnosis"] == "retrieved_but_dropped"
    )
    missed_count = sum(
        1 for r in results for p in r["paper_results"] if p["diagnosis"] == "missed_in_retrieval"
    )
    doi_ok_count = sum(r["doi_grounded"] for r in results)
    budget_ok_count = sum(r["budget_ok"] for r in results)
    avg_dois = round(sum(r["answer_doi_count"] for r in results) / n, 1)
    avg_steps = round(sum(r["step_count"] for r in results) / n, 2)
    avg_latency = round(sum(r["latency_sec"] for r in results) / n, 2)
    avg_tokens = round(sum(r["total_tokens"] for r in results) / n, 1)
    sum_dois = sum(r["answer_doi_count"] for r in results)
    overall_core_precision = round(sum_report / sum_dois * 100, 1) if sum_dois > 0 else 0.0

    summary = {
        "mode": mode_tag,
        "max_papers": cap_label,
        "total_topics": n,
        "total_core_papers": sum_core,
        "report_hits": sum_report,
        "report_recall_at_5": round(sum_report / sum_core * 100, 1) if sum_core else 0.0,
        "retrieval_hits": sum_retrieval,
        "retrieval_recall_at_5": round(sum_retrieval / sum_core * 100, 1) if sum_core else 0.0,
        "missed_in_retrieval": missed_count,
        "retrieved_but_dropped": dropped_count,
        "budget_compliance_count": budget_ok_count,
        "budget_compliance_rate": round(budget_ok_count / n * 100, 1),
        "avg_cited_dois": avg_dois,
        "overall_core_precision": overall_core_precision,
        "doi_grounding_rate": round(doi_ok_count / n * 100, 1),
        "avg_steps": avg_steps,
        "avg_latency_sec": avg_latency,
        "avg_total_tokens": avg_tokens,
    }

    REPORT_PATH.write_text(
        json.dumps({"summary": summary, "results": results}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 82)
    print(f"核心论文召回总成绩单（{mode_tag} | 已保存至 eval/core_papers_report.json）")
    print("=" * 82)
    print(f"报告精选 Recall@5 : {sum_report}/{sum_core} ({summary['report_recall_at_5']}%)")
    print(f"工具检索 Recall@5 : {sum_retrieval}/{sum_core} ({summary['retrieval_recall_at_5']}%)")
    print(f"漏检归因（检索侧）: {missed_count} 篇  |  检出未选（排序侧）: {dropped_count} 篇")
    if cap_label is not None:
        print(f"篇数约束遵循率    : {budget_ok_count}/{n} ({summary['budget_compliance_rate']}%) | 平均输出 {avg_dois} 篇/报告 | 核心浓度 {overall_core_precision}%")
    print(f"DOI 真实溯源率    : {doi_ok_count}/{n} ({summary['doi_grounding_rate']}%)")
    print(f"平均模型轮次      : {avg_steps} 轮  |  平均延迟: {avg_latency} s  |  平均 Token: {avg_tokens}")


if __name__ == "__main__":
    main()
