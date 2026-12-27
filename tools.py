"""
学术情报研究 Agent —— 工具层 (tools.py)

包含 3 个使用 @tool 装饰器定义的真实工具：
1. search_openalex_papers : 检索 OpenAlex 全球开放学术文献（含标题、年份、作者、引用量、DOI、摘要片段）
2. analyze_topic_stats    : 用 Python 精确统计某研究主题的发文趋势、引用分布与高引 Top 5（杜绝模型口算出错）
3. save_research_brief    : 将最终带真实 DOI 溯源的研究简报保存为本地 Markdown 文件
"""

from __future__ import annotations

import json
import os
import re
import statistics
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Any

import requests
from langchain_core.tools import tool

OPENALEX_URL = "https://api.openalex.org/works"
ARXIV_URL = "https://export.arxiv.org/api/query"
OUTPUT_DIR = Path(__file__).parent / "outputs"


def _build_openalex_headers(include_api_key: bool = True) -> dict[str, str]:
    """构造请求头；仅在访问 OpenAlex 时附带 Authorization: Bearer API Key。"""
    mailto = os.getenv("OPENALEX_MAILTO", "").strip().strip('"').strip("'")
    headers: dict[str, str] = (
        {"User-Agent": f"AcademicResearchAgent/2.0 (mailto:{mailto})"}
        if mailto
        else {"User-Agent": "AcademicResearchAgent/2.0"}
    )
    if include_api_key:
        api_key = os.getenv("OPENALEX_API_KEY", "").strip().strip('"').strip("'")
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
    return headers


def _format_openalex_error(exc: Exception, action_label: str) -> str:
    """将异常分类为结构化 JSON，区分“可换词重试”与“限流/系统错误须立即止损”。"""
    if isinstance(exc, requests.HTTPError) and exc.response is not None:
        status_code = exc.response.status_code
        if status_code == 429:
            return json.dumps(
                {
                    "error_type": "rate_limit",
                    "status_code": 429,
                    "stop_retrying": True,
                    "fallback_tool": "search_arxiv_papers",
                    "message": (
                        f"{action_label}触发 OpenAlex HTTP 429 速率限制。"
                        "禁止换关键词重试 OpenAlex；若用户需要查找 AI/CS 领域代表论文，可降级调用 search_arxiv_papers 补充，"
                        "并如实声明 OpenAlex 统计总量暂不可用。"
                    ),
                },
                ensure_ascii=False,
            )
        return json.dumps(
            {
                "error_type": "auth_error" if status_code in (401, 403) else "http_error",
                "status_code": status_code,
                "stop_retrying": status_code in (401, 403) or status_code >= 500,
                "message": (
                    f"{action_label}失败（HTTP {status_code}）：{exc}"
                    + ("。请检查 .env 中的 OPENALEX_API_KEY 是否正确且已通过邮箱激活。" if status_code in (401, 403) else "")
                ),
            },
            ensure_ascii=False,
        )

    return json.dumps(
        {
            "error_type": "network_error",
            "stop_retrying": True,
            "message": f"{action_label}网络异常（{type(exc).__name__}）：{exc}。请勿连续重试，如实告知用户。",
        },
        ensure_ascii=False,
    )


def _reconstruct_abstract(inverted_index: dict[str, list[int]] | None, max_chars: int = 280) -> str:
    """OpenAlex 的摘要以倒排索引格式存储，这里将其还原为可读文本片段。"""
    if not inverted_index:
        return ""
    position_to_word: dict[int, str] = {}
    for word, positions in inverted_index.items():
        for pos in positions:
            position_to_word[pos] = word
    text = " ".join(position_to_word[i] for i in sorted(position_to_word))
    if len(text) > max_chars:
        return text[:max_chars].rstrip() + "..."
    return text


def _fetch_openalex(
    query: str,
    year_from: int = 2022,
    per_page: int = 15,
    sort_by: str = "relevance",
    search_field: str = "title_and_abstract",
) -> dict[str, Any]:
    """统一封装 OpenAlex HTTP 请求与基础参数。"""
    per_page = max(1, min(per_page, 50))
    field = "title" if search_field == "title" else "title_and_abstract"
    # 支持 title_and_abstract.search（默认宽召回）或 title.search（精准标题防摘要噪声），把逗号换成空格防破坏 OpenAlex filter 语法
    clean_query = query.replace(",", " ").strip()
    params: dict[str, Any] = {
        "filter": f"{field}.search:{clean_query},from_publication_date:{year_from}-01-01",
        "per-page": per_page,
    }
    if sort_by == "citations":
        params["sort"] = "cited_by_count:desc"
    elif sort_by == "date":
        params["sort"] = "publication_date:desc"

    mailto = os.getenv("OPENALEX_MAILTO", "").strip().strip('"').strip("'")
    if mailto:
        params["mailto"] = mailto

    openalex_api_key = os.getenv("OPENALEX_API_KEY", "").strip().strip('"').strip("'")
    if openalex_api_key:
        params["api_key"] = openalex_api_key

    resp = requests.get(
        OPENALEX_URL,
        params=params,
        headers=_build_openalex_headers(),
        timeout=20,
    )
    resp.raise_for_status()
    return resp.json()


@tool
def search_openalex_papers(
    query: str,
    year_from: int = 2022,
    limit: int = 15,
    sort_by: str = "relevance",
    search_field: str = "title_and_abstract",
) -> str:
    """检索 OpenAlex 真实学术文献，返回标题、年份、作者、发表来源、引用量、DOI 和摘要片段。

    OpenAlex 布尔检索规范（务必遵守）：
    - 【固定概念加双引号】如 `"shared manufacturing"`、`"Agentic RAG"`，防止拆词漂移；但不要把泛化缩写或动作词写死成单一词形双引号（如缩写与全称宜用 `("LLM" OR "large language model")`，动作词宜用 `detect OR detection`）。
    - 【同义词用大写 OR】如 `"shared manufacturing" OR "shared factory"`，提升召回率。
    - 【严禁堆砌长串空格词】空格默认是严格 AND（必须同时命中），一次 query 尽量不超过 2~3 个核心词；
      若需调研多个子方向，请拆成多条短查询分别调用本工具。
    - 英文学术术语召回率远高于中文。
    - sort_by 可选 "relevance"（按相关性，默认）、"citations"（按被引次数降序）或 "date"（按发表日期从新到旧降序）：
      调研全周期核心/高引代表作时传 "citations"；抓近 1~2 年高质新作时将 year_from 动态设为近 1~2 年并配合 "citations"（极新方向可用 "relevance"）；仅当用户明确要求按发布时间倒序时再传 "date"。
    - search_field 可选 "title_and_abstract"（搜标题+摘要，默认）或 "title"（仅搜标题，适合专有垂直领域词防摘要无关高引占坑）。
    - limit 默认 15（单次硬上限 15），核心主查询建议填 15，细分补充查询可填 8~12。
    """
    resolved_field = "title" if search_field == "title" else "title_and_abstract"
    try:
        data = _fetch_openalex(
            query=query,
            year_from=year_from,
            per_page=min(limit, 15),
            sort_by=sort_by,
            search_field=resolved_field,
        )
    except Exception as exc:
        return _format_openalex_error(exc, "OpenAlex 检索")

    total_count = data.get("meta", {}).get("count", 0)
    if total_count == 0:
        return json.dumps(
            {
                "error_type": "no_results",
                "stop_retrying": False,
                "query": query,
                "year_from": year_from,
                "search_field": resolved_field,
                "total_matched_in_openalex": 0,
                "papers": [],
                "message": "未检索到相关论文。允许尝试扩展同义词/英文全称、切换 search_field 或放宽 year_from 后最多重搜 1 次。",
            },
            ensure_ascii=False,
        )
    papers: list[dict[str, Any]] = []
    for item in data.get("results", []):
        authors = [
            a.get("author", {}).get("display_name", "")
            for a in item.get("authorships", [])[:3]
            if a.get("author", {}).get("display_name")
        ]
        source = (item.get("primary_location") or {}).get("source") or {}
        venue = source.get("display_name") or "Unknown Venue"
        papers.append(
            {
                "title": item.get("title") or "Untitled",
                "year": item.get("publication_year"),
                "publication_date": item.get("publication_date") or "",
                "authors": authors,
                "venue": venue,
                "cited_by_count": item.get("cited_by_count", 0),
                "doi": item.get("doi") or item.get("id"),
                "abstract_snippet": _reconstruct_abstract(item.get("abstract_inverted_index")),
            }
        )

    return json.dumps(
        {
            "query": query,
            "year_from": year_from,
            "sort_by": sort_by,
            "search_field": resolved_field,
            "total_matched_in_openalex": total_count,
            "returned_count": len(papers),
            "papers": papers,
        },
        ensure_ascii=False,
    )


@tool
def analyze_topic_stats(
    query: str,
    year_from: int = 2020,
    sample_size: int = 25,
) -> str:
    """对 OpenAlex 检索到的某一主题论文进行精确统计分析（由 Python 计算，杜绝口算错误）。

    返回内容包括：
    - OpenAlex 匹配总篇数与本次抽样篇数
    - 抽样样本的按年份发文分布
    - 平均引用量与中位数引用量
    - 被引量最高的 Top 5 论文（含真实标题、年份、引用量与 DOI）

    使用建议：
    - 当用户询问“某方向发文趋势、平均引用量、高引代表作统计、两方向对比数据”时调用。
    - 为避免宽泛词被无关高引论文污染，query 优先使用带双引号的精确核心短语（如 `"shared manufacturing"`、`"Agentic RAG"`）。
    """
    try:
        data = _fetch_openalex(
            query=query,
            year_from=year_from,
            per_page=min(sample_size, 50),
            sort_by="citations",
        )
    except Exception as exc:
        return _format_openalex_error(exc, "OpenAlex 统计")

    results = data.get("results", [])
    if not results:
        return json.dumps(
            {
                "error_type": "no_results",
                "stop_retrying": False,
                "query": query,
                "year_from": year_from,
                "total_matched_in_openalex": 0,
                "message": "未检索到相关论文。允许尝试扩展同义词/英文全称或放宽 year_from 后最多重搜 1 次。",
            },
            ensure_ascii=False,
        )

    years = Counter(str(r.get("publication_year")) for r in results if r.get("publication_year"))
    citations = [int(r.get("cited_by_count", 0)) for r in results]
    top_5 = [
        {
            "title": r.get("title") or "Untitled",
            "year": r.get("publication_year"),
            "cited_by_count": r.get("cited_by_count", 0),
            "doi": r.get("doi") or r.get("id"),
        }
        for r in results[:5]
    ]

    stats = {
        "query": query,
        "year_from": year_from,
        "total_matched_in_openalex": data.get("meta", {}).get("count", 0),
        "sampled_top_cited_count": len(results),
        "yearly_distribution_in_sample": dict(sorted(years.items())),
        "avg_citations_in_sample": round(sum(citations) / len(citations), 1),
        "median_citations_in_sample": round(statistics.median(citations), 1),
        "top_5_cited_papers": top_5,
    }
    return json.dumps(stats, ensure_ascii=False)


@tool
def save_research_brief(filename: str, content: str) -> str:
    """将整理好的 Markdown 研究简报保存到本地 outputs/ 目录。

    仅在用户明确要求“保存/导出简报或报告”时调用。
    参数 filename: 文件名（不含路径，例如 agentic_rag_brief.md）。
    参数 content: 完整的 Markdown 格式研究简报正文（必须包含真实参考文献与 DOI）。
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = re.sub(r'[\\/:*?"<>|]+', "_", filename.strip())
    if not safe_name:
        safe_name = "research_brief.md"
    if not safe_name.endswith(".md"):
        safe_name += ".md"

    target = OUTPUT_DIR / safe_name
    target.write_text(content, encoding="utf-8")
    return json.dumps(
        {"status": "saved", "path": str(target), "chars": len(content)},
        ensure_ascii=False,
    )


@tool
def search_arxiv_papers(
    query: str,
    limit: int = 8,
    sort_by: str = "relevance",
) -> str:
    """检索 arXiv 开放预印本数据库（免 Key，AI / CS / RAG / Agent 最新预印本极快极全）。

    参数 sort_by 可选：
    - "relevance"（默认，按相关性）
    - "date"（按提交时间从新到旧降序 submittedDate——仅在用户明确要求最新预印本，或 OpenAlex 限流降级时按需使用）
    返回每篇论文的真实标题、发布日期、前 3 位作者、arXiv ID/链接和摘要片段。
    注意：arXiv 不提供被引次数（cited_by_count），无法替代 OpenAlex 做引用量统计。
    """
    max_results = max(1, min(limit, 15))
    arxiv_sort = "submittedDate" if sort_by == "date" else "relevance"
    params = {
        "search_query": f"all:{query}",
        "start": 0,
        "max_results": max_results,
        "sortBy": arxiv_sort,
        "sortOrder": "descending",
    }
    try:
        resp = requests.get(
            ARXIV_URL,
            params=params,
            headers=_build_openalex_headers(include_api_key=False),
            timeout=20,
        )
        resp.raise_for_status()
    except Exception as exc:
        return json.dumps(
            {
                "error_type": "arxiv_error",
                "stop_retrying": True,
                "message": f"arXiv 检索失败（{type(exc).__name__}）：{exc}",
            },
            ensure_ascii=False,
        )

    ns = {"atom": "http://www.w3.org/2005/Atom"}
    root = ET.fromstring(resp.text)
    papers: list[dict[str, Any]] = []
    for entry in root.findall("atom:entry", ns):
        title_el = entry.find("atom:title", ns)
        id_el = entry.find("atom:id", ns)
        pub_el = entry.find("atom:published", ns)
        sum_el = entry.find("atom:summary", ns)

        title = " ".join((title_el.text or "").split()) if title_el is not None else "Untitled"
        arxiv_url = (id_el.text or "").strip() if id_el is not None else ""
        published = (pub_el.text or "")[:10] if pub_el is not None else ""
        summary = " ".join((sum_el.text or "").split()) if sum_el is not None else ""
        if len(summary) > 280:
            summary = summary[:280].rstrip() + "..."
        authors = [
            (a.find("atom:name", ns).text or "").strip()
            for a in entry.findall("atom:author", ns)[:3]
            if a.find("atom:name", ns) is not None and a.find("atom:name", ns).text
        ]
        papers.append(
            {
                "title": title,
                "published_date": published,
                "authors": authors,
                "source": "arXiv",
                "url": arxiv_url,
                "abstract_snippet": summary,
            }
        )

    return json.dumps(
        {
            "source": "arXiv",
            "query": query,
            "returned_count": len(papers),
            "note": "arXiv 返回预印本信息，不包含被引次数统计。",
            "papers": papers,
        },
        ensure_ascii=False,
    )


ALL_TOOLS = [
    search_openalex_papers,
    analyze_topic_stats,
    search_arxiv_papers,
    save_research_brief,
]
