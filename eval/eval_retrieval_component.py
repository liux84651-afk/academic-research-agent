"""
学术情报研究 Agent —— 4.5 组件级检索评估脚本 (eval/eval_retrieval_component.py)

严格对标吴恩达《Agentic AI》第 4.4 / 4.5 节（组件级评估 Component-Level Evaluation）：
- 只隔离并运行「文献检索组件」（LLM 生成英文布尔检索式 + 执行 OpenAlex/arXiv 工具）；
- 彻底跳过长报告撰写、多轮总结与引用核查节点，避免后续生成随机性噪声，并将单题 Token 成本降低约 90%+；
- 用确定性代码对照 core_papers_dataset.json（10 主题 × 每题 8 篇 OpenAlex 核验核心论文 = 80 篇），
  计算信息检索核心指标：
    1. Retrieval Recall（8 篇核心论文搜全了几篇）
    2. Unique Retrieved Pool（去重后一共搜回多少篇候选论文，透明监控防止靠暴力放大 limit 刷召回）
    3. Core Precision & F1（在搜回候选池中的核心论文命中密度与综合 F1）
    4. Pass/Fail 阈值判定（类似 4.5 的 min_ratio 开关，默认召回 >= 75% 即 6/8 视为达标）
    5. 完整打印模型生成的每条检索式，方便一眼定位漏检根因！

运行方式（在 my_agent 目录下）：
    uv run python eval/eval_retrieval_component.py                    # 跑全部 10 题（80 篇核心论文，默认 1 轮检索）
    uv run python eval/eval_retrieval_component.py --ids C05 C06 C07  # 只测指定 3 题，花极少 Token 快速调优
    uv run python eval/eval_retrieval_component.py --max-rounds 2     # 允许最多 2 轮检索补漏（仍不写报告）
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_openai import ChatOpenAI

import agent as academic_agent
from tools import analyze_topic_stats, search_arxiv_papers, search_openalex_papers

load_dotenv(ROOT_DIR / ".env")

DATASET_PATH = Path(__file__).parent / "core_papers_dataset.json"
REPORT_PATH = Path(__file__).parent / "retrieval_component_report.json"

RETRIEVAL_TOOLS = [search_openalex_papers, analyze_topic_stats, search_arxiv_papers]
RETRIEVAL_TOOL_MAP = {t.name: t for t in RETRIEVAL_TOOLS}


def normalize_text(text: str) -> str:
    """将文本统一转为小写 ASCII 字母数字空格序列，消除标点、连字符、引号与 emoji 差异。"""
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def normalize_doi_id(doi: str) -> str:
    """提取标准化 DOI 主体（去掉 https://doi.org/ 前缀与末尾标点）。"""
    cleaned = doi.strip().lower()
    cleaned = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", cleaned)
    return cleaned.rstrip(".,;:)]}>\"'`。")


def match_core_paper(text: str, paper: dict[str, Any]) -> tuple[bool, str]:
    """判断给定检索结果中是否命中某篇核心论文（优先 DOI 精确匹配，其次标准化完整标题匹配）。"""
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


def extract_unique_retrieved_papers(tool_outputs: list[str]) -> list[dict[str, Any]]:
    """从各检索工具的 JSON 返回中提取并按 DOI/标题去重，统计真实候选池大小。"""
    seen: set[str] = set()
    unique_papers: list[dict[str, Any]] = []

    for raw in tool_outputs:
        try:
            payload = json.loads(raw)
        except Exception:
            continue
        if not isinstance(payload, dict):
            continue

        batch: list[dict[str, Any]] = []
        if isinstance(payload.get("papers"), list):
            batch.extend(payload["papers"])
        if isinstance(payload.get("top_5_cited_papers"), list):
            batch.extend(payload["top_5_cited_papers"])

        for p in batch:
            if not isinstance(p, dict):
                continue
            doi_key = normalize_doi_id(str(p.get("doi") or ""))
            title_key = normalize_text(str(p.get("title") or ""))
            dedup_key = doi_key if len(doi_key) > 8 else title_key
            if not dedup_key or dedup_key in seen:
                continue
            seen.add(dedup_key)
            unique_papers.append(p)

    return unique_papers


def build_retrieval_planner(
    model_name: str = "deepseek-chat",
    base_url: str = "https://api.deepseek.com",
    api_key: str | None = None,
    temperature: float = 0.2,
):
    """构建独立的检索规划模型（仅绑定检索类工具，不绑定写文件工具）。"""
    resolved_key = api_key or os.getenv("DEEPSEEK_API_KEY")
    if not resolved_key:
        raise ValueError("未检测到 DEEPSEEK_API_KEY，无法运行检索组件评估。")
    llm = ChatOpenAI(
        model=model_name,
        api_key=resolved_key,
        base_url=base_url,
        temperature=temperature,
    )
    return llm.bind_tools(RETRIEVAL_TOOLS)


def run_retrieval_component(
    planner: Any,
    question: str,
    max_rounds: int = 1,
) -> dict[str, Any]:
    """独立运行「文献检索组件」（对标 4.5 的 find_references）：

    只执行检索规划 + 真实工具调用，拿回论文池立刻返回，绝不生成最终长报告！
    """
    messages: list[Any] = [
        SystemMessage(content=academic_agent.SYSTEM_PROMPT),
        HumanMessage(content=question),
    ]
    queries_issued: list[dict[str, Any]] = []
    tool_outputs: list[str] = []
    llm_rounds = 0
    input_tokens = 0
    output_tokens = 0

    t0 = time.perf_counter()
    for _ in range(max_rounds):
        response: AIMessage = planner.invoke(messages)
        llm_rounds += 1
        usage = response.usage_metadata or {}
        input_tokens += int(usage.get("input_tokens", 0))
        output_tokens += int(usage.get("output_tokens", 0))
        messages.append(response)

        if not response.tool_calls:
            break

        for tc in response.tool_calls:
            name = tc["name"]
            args = tc.get("args", {})
            queries_issued.append({"name": name, "args": args})
            tool_fn = RETRIEVAL_TOOL_MAP.get(name)
            if tool_fn is None:
                obs = json.dumps({"error": f"非检索工具已跳过：{name}"}, ensure_ascii=False)
            else:
                try:
                    obs = str(tool_fn.invoke(args))
                except Exception as exc:
                    obs = json.dumps({"error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False)
            tool_outputs.append(obs)
            messages.append(ToolMessage(content=obs, tool_call_id=tc["id"]))

    latency_sec = round(time.perf_counter() - t0, 2)
    return {
        "queries_issued": queries_issued,
        "tool_outputs": tool_outputs,
        "llm_rounds": llm_rounds,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "latency_sec": latency_sec,
    }


def evaluate_retrieval_topic(
    planner: Any,
    item: dict[str, Any],
    max_rounds: int = 1,
    min_recall: float = 0.75,
) -> dict[str, Any]:
    """对单个科研主题执行组件级检索评估，返回客观 Recall / Precision / F1 与漏检明细。"""
    comp = run_retrieval_component(planner, item["question"], max_rounds=max_rounds)
    unique_papers = extract_unique_retrieved_papers(comp["tool_outputs"])
    tool_corpus = "\n".join(comp["tool_outputs"])

    paper_results: list[dict[str, Any]] = []
    hits = 0
    for paper in item["core_papers"]:
        found, match_by = match_core_paper(tool_corpus, paper)
        if found:
            hits += 1
        paper_results.append(
            {
                "title": paper["title"],
                "year": paper["year"],
                "cited_by_count": paper["cited_by_count"],
                "doi": paper["doi"],
                "found": found,
                "match_by": match_by,
            }
        )

    total_core = len(item["core_papers"])
    pool_size = len(unique_papers)
    recall = hits / total_core if total_core else 0.0
    precision = hits / pool_size if pool_size else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    passed = recall >= min_recall

    return {
        "id": item["id"],
        "topic": item["topic"],
        "question": item["question"],
        "passed": passed,
        "hits": hits,
        "total_core": total_core,
        "retrieval_recall": round(recall * 100, 1),
        "unique_retrieved_papers": pool_size,
        "core_precision": round(precision * 100, 1),
        "f1_score": round(f1 * 100, 1),
        "query_count": len(comp["queries_issued"]),
        "queries_issued": comp["queries_issued"],
        "paper_results": paper_results,
        "llm_rounds": comp["llm_rounds"],
        "latency_sec": comp["latency_sec"],
        "input_tokens": comp["input_tokens"],
        "output_tokens": comp["output_tokens"],
        "total_tokens": comp["total_tokens"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="4.5 组件级文献检索评估（只看是否搜全，不写报告）")
    parser.add_argument("--ids", nargs="+", help="只运行指定题号，例如：--ids C05 C06 C07")
    parser.add_argument(
        "--max-rounds",
        type=int,
        default=1,
        help="检索组件最大 LLM 规划轮数（默认 1 轮，极低 Token 成本；可设 2 测补漏轮）",
    )
    parser.add_argument(
        "--min-recall",
        type=float,
        default=0.75,
        help="单题达标召回率阈值（默认 0.75，即 8 篇中搜全 >=6 篇判 PASS）",
    )
    args = parser.parse_args()

    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    if args.ids:
        target_ids = {x.upper() for x in args.ids}
        dataset = [item for item in dataset if item["id"].upper() in target_ids]
        if not dataset:
            print(f"未找到匹配的题号：{args.ids}")
            sys.exit(1)

    planner = build_retrieval_planner()
    total_expected = sum(len(item["core_papers"]) for item in dataset)

    print("=" * 84)
    print(
        f"4.5 组件级检索评估：共 {len(dataset)} 个主题 / {total_expected} 篇核心论文"
        f"（仅跑检索组件 | max_rounds={args.max_rounds} | 达标阈值>={args.min_recall:.0%}）"
    )
    print("=" * 84)

    results: list[dict[str, Any]] = []
    for idx, item in enumerate(dataset, start=1):
        print(f"\n[{idx}/{len(dataset)}] {item['id']} | {item['topic']}")
        res = evaluate_retrieval_topic(
            planner,
            item,
            max_rounds=args.max_rounds,
            min_recall=args.min_recall,
        )
        results.append(res)

        status = "PASS" if res["passed"] else "FAIL"
        print(
            f"  -> {status} | 搜全 {res['hits']}/{res['total_core']} ({res['retrieval_recall']}%) | "
            f"去重候选池={res['unique_retrieved_papers']}篇 | 查准={res['core_precision']}% | F1={res['f1_score']}% | "
            f"耗时={res['latency_sec']}s | Tokens={res['total_tokens']}"
        )
        print("     [发出的检索式]")
        for q_idx, q in enumerate(res["queries_issued"], start=1):
            print(f"       #{q_idx} {q['name']}({q['args']})")
        for p in res["paper_results"]:
            tag = f"✓ 搜到({p['match_by']})" if p["found"] else "✗ 漏检"
            print(f"     [{tag}] ({p['year']}, {p['cited_by_count']}引) {p['title']}")

    n = len(results)
    sum_core = sum(r["total_core"] for r in results)
    sum_hits = sum(r["hits"] for r in results)
    sum_pool = sum(r["unique_retrieved_papers"] for r in results)
    pass_count = sum(r["passed"] for r in results)

    micro_recall = sum_hits / sum_core if sum_core else 0.0
    micro_precision = sum_hits / sum_pool if sum_pool else 0.0
    micro_f1 = (
        2 * micro_precision * micro_recall / (micro_precision + micro_recall)
        if (micro_precision + micro_recall) > 0
        else 0.0
    )
    avg_pool = round(sum_pool / n, 1)
    avg_latency = round(sum(r["latency_sec"] for r in results) / n, 2)
    avg_tokens = round(sum(r["total_tokens"] for r in results) / n, 1)
    total_tokens_all = sum(r["total_tokens"] for r in results)

    summary = {
        "eval_type": "component_level_retrieval",
        "max_rounds": args.max_rounds,
        "min_recall_threshold": args.min_recall,
        "total_topics": n,
        "passed_topics": pass_count,
        "topic_pass_rate": round(pass_count / n * 100, 1),
        "total_core_papers": sum_core,
        "total_hits": sum_hits,
        "retrieval_recall": round(micro_recall * 100, 1),
        "total_unique_retrieved_papers": sum_pool,
        "avg_unique_retrieved_papers": avg_pool,
        "core_precision": round(micro_precision * 100, 1),
        "f1_score": round(micro_f1 * 100, 1),
        "avg_latency_sec": avg_latency,
        "avg_tokens_per_topic": avg_tokens,
        "total_tokens_all_topics": total_tokens_all,
    }

    REPORT_PATH.write_text(
        json.dumps({"summary": summary, "results": results}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 84)
    print("4.5 组件级检索总成绩单（已保存至 eval/retrieval_component_report.json）")
    print("=" * 84)
    print(f"核心论文总召回率 : {sum_hits}/{sum_core} ({summary['retrieval_recall']}%)")
    print(f"主题达标率       : {pass_count}/{n} ({summary['topic_pass_rate']}%)  [阈值 >= {args.min_recall:.0%}]")
    print(f"候选池与精度     : 均搜回 {avg_pool} 篇/题（去重） | 核心查准 {summary['core_precision']}% | F1 {summary['f1_score']}%")
    print(f"成本与速度       : 单题均值 {avg_tokens} Tokens / {avg_latency} s  （{n} 题总计仅 {total_tokens_all} Tokens）")


if __name__ == "__main__":
    main()
