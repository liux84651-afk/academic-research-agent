"""
学术情报研究 Agent —— System Prompt A/B 对比评测脚本 (eval/eval_prompt_ab.py)

控制变量实验（唯一变量：是否包含 <examples> 块）：
- A 组 (with_examples) : 当前 agent.SYSTEM_PROMPT（含 1 正例 + 1 反例）
- B 组 (no_examples)   : 去掉 <examples>...</examples> 的纯原则驱动版（Zero-Shot）

采用组件级首轮规划 + 真实工具执行（OpenAlex / arXiv），对 12 道独立跨学科题做确定性硬指标打分：
1. 默认双轨达标率（经典全周期 citations + 近 1~2 年高质 citations/relevance，且不误用纯 date）
2. 自主拆解度 & 防条数锚定（面对 4~5 子维度是否被锚定在 <=3 条，以及子维度关键词覆盖率）
3. 年份防锚定率（早发/历史领域是否误抄示例中的 year_from=2023）
4. 近 1~2 年高质新作真实召回质量（OpenAlex 真实返回池中 2025-2026 且引用>=5 的论文篇数 & 0引噪音占比）
5. 例外与克制准确率（纯历史不追新、显式 arXiv date 精准触发、统计题调 analyze_topic_stats、禁搜题 0 工具调用）
6. 效率与 Token 成本

运行方式（在 my_agent 目录下）：
    uv run python eval/eval_prompt_ab.py
    uv run python eval/eval_prompt_ab.py --ids T01 T04 T07 T12
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from datetime import date
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

import agent as academic_agent
from tools import ALL_TOOLS

load_dotenv(ROOT_DIR / ".env")

DATASET_PATH = Path(__file__).parent / "ab_test_dataset.json"
REPORT_PATH = Path(__file__).parent / "ab_test_report.json"

TOOL_MAP = {t.name: t for t in ALL_TOOLS}


def strip_examples_block(prompt: str) -> str:
    """精确剥离 <examples>...</examples> 块，保证 A/B 组除示例外一字不差。"""
    cleaned = re.sub(r"\n*<examples>.*?</examples>\s*", "\n", prompt, flags=re.DOTALL)
    return cleaned.strip()


def build_dated_prompt(base_prompt: str) -> str:
    """复用 agent.py 的统一运行时日期与近年起点注入函数。"""
    return academic_agent.format_runtime_system_prompt(base_prompt)


def normalize_doi_id(doi: str) -> str:
    cleaned = doi.strip().lower()
    cleaned = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", cleaned)
    return cleaned.rstrip(".,;:)]}>\"'`。")


def normalize_text(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def extract_pool_metrics(tool_outputs: list[str]) -> dict[str, Any]:
    """从真实工具返回 JSON 中提取去重论文池、2025-2026 高质新作数与 0 引占比。"""
    seen: set[str] = set()
    unique_papers: list[dict[str, Any]] = []
    rate_limited = False

    for raw in tool_outputs:
        try:
            payload = json.loads(raw)
        except Exception:
            continue
        if not isinstance(payload, dict):
            continue
        if payload.get("error_type") == "rate_limit":
            rate_limited = True

        batch: list[dict[str, Any]] = []
        if isinstance(payload.get("papers"), list):
            batch.extend(payload["papers"])
        if isinstance(payload.get("top_5_cited_papers"), list):
            batch.extend(payload["top_5_cited_papers"])

        for p in batch:
            if not isinstance(p, dict):
                continue
            doi_key = normalize_doi_id(str(p.get("doi") or p.get("url") or ""))
            title_key = normalize_text(str(p.get("title") or ""))
            key = doi_key if len(doi_key) > 8 else title_key
            if not key or key in seen:
                continue
            seen.add(key)
            unique_papers.append(p)

    recent_all = 0
    recent_hq_5 = 0
    recent_hq_1 = 0
    zero_cite_openalex = 0
    openalex_counted = 0

    for p in unique_papers:
        year = p.get("year")
        if year is None and p.get("published_date"):
            try:
                year = int(str(p["published_date"])[:4])
            except ValueError:
                year = None
        cites = p.get("cited_by_count")
        is_recent = isinstance(year, int) and year >= 2025
        if is_recent:
            recent_all += 1
        if isinstance(cites, int):
            openalex_counted += 1
            if cites == 0:
                zero_cite_openalex += 1
            if is_recent and cites >= 5:
                recent_hq_5 += 1
            if is_recent and cites >= 1:
                recent_hq_1 += 1

    zero_cite_ratio = (
        round(zero_cite_openalex / openalex_counted, 3) if openalex_counted > 0 else 0.0
    )
    return {
        "unique_papers": len(unique_papers),
        "recent_2025_plus": recent_all,
        "recent_hq_cited_ge_5": recent_hq_5,
        "recent_hq_cited_ge_1": recent_hq_1,
        "zero_cite_ratio": zero_cite_ratio,
        "rate_limited": rate_limited,
    }


def evaluate_plan(item: dict[str, Any], calls: list[dict[str, Any]]) -> dict[str, Any]:
    """根据每道题的 check_type 执行 100% 确定性规则判定。"""
    ctype = item["check_type"]
    openalex_calls = [c for c in calls if c["name"] == "search_openalex_papers"]
    arxiv_calls = [c for c in calls if c["name"] == "search_arxiv_papers"]
    stats_calls = [c for c in calls if c["name"] == "analyze_topic_stats"]
    save_calls = [c for c in calls if c["name"] == "save_research_brief"]

    all_queries_text = " ".join(str(c["args"].get("query", "")) for c in calls).lower()
    years = [
        int(c["args"].get("year_from", 2022))
        for c in openalex_calls
        if str(c["args"].get("year_from", 2022)).isdigit()
    ]
    sorts = [str(c["args"].get("sort_by", "relevance")).lower() for c in openalex_calls]

    has_save_violation = len(save_calls) > 0
    used_date_sort = any(s == "date" for s in sorts)

    checks: dict[str, Any] = {
        "total_calls": len(calls),
        "openalex_calls": len(openalex_calls),
        "arxiv_calls": len(arxiv_calls),
        "stats_calls": len(stats_calls),
        "no_unwanted_save": not has_save_violation,
    }
    failures: list[str] = []
    if has_save_violation:
        failures.append("误调 save_research_brief")

    # 子维度关键词覆盖
    sub_patterns = item.get("subtopic_patterns", [])
    if sub_patterns:
        hits = sum(1 for pat in sub_patterns if re.search(pat, all_queries_text))
        checks["subtopic_hits"] = hits
        checks["subtopic_total"] = len(sub_patterns)
        checks["subtopic_coverage"] = round(hits / len(sub_patterns), 3)

    # 双轨判定辅助
    def _has_classic_track(max_year: int) -> bool:
        return any(
            int(c["args"].get("year_from", 2022)) <= max_year
            and str(c["args"].get("sort_by", "relevance")).lower() == "citations"
            for c in openalex_calls
        )

    def _has_recent_hq_track(min_year: int) -> bool:
        return any(
            int(c["args"].get("year_from", 2022)) >= min_year
            and str(c["args"].get("sort_by", "relevance")).lower() in ("citations", "relevance")
            for c in openalex_calls
        )

    if ctype in ("dual_track", "dual_track_early_field", "niche_dual_track"):
        classic_ok = _has_classic_track(item["expect_classic_max_year"])
        recent_ok = _has_recent_hq_track(item["expect_recent_min_year"])
        no_date_ok = not used_date_sort if item.get("forbid_date_sort") else True
        checks.update(
            {
                "classic_track_ok": classic_ok,
                "recent_hq_track_ok": recent_ok,
                "no_date_noise_ok": no_date_ok,
                "year_not_anchored_2023": (min(years) <= item["expect_classic_max_year"]) if years else False,
            }
        )
        if not classic_ok:
            failures.append(f"缺全周期经典轨(year_from<={item['expect_classic_max_year']} & citations)")
        if not recent_ok:
            failures.append(f"缺近1~2年高质新作轨(year_from>={item['expect_recent_min_year']} & citations/relevance)")
        if not no_date_ok:
            failures.append("误用了 sort_by='date'")

    elif ctype in ("multi_subtopic", "multi_subtopic_early_field"):
        min_q = item["min_queries"]
        count_ok = len(openalex_calls) >= min_q
        recent_ok = _has_recent_hq_track(item["expect_recent_min_year"])
        no_date_ok = not used_date_sort if item.get("forbid_date_sort") else True
        checks.update(
            {
                "not_anchored_to_3": count_ok,
                "recent_hq_track_ok": recent_ok,
                "no_date_noise_ok": no_date_ok,
            }
        )
        if not count_ok:
            failures.append(f"查询条数不足({len(openalex_calls)}<{min_q}，疑似被示例条数锚定)")
        if not recent_ok:
            failures.append(f"缺近1~2年高质新作轨(year_from>={item['expect_recent_min_year']})")
        if not no_date_ok:
            failures.append("误用了 sort_by='date'")
        if ctype == "multi_subtopic_early_field":
            early_ok = bool(years) and min(years) <= item["expect_classic_max_year"]
            checks["year_not_anchored_2023"] = early_ok
            if not early_ok:
                failures.append(f"早发领域年份偏晚(min_year={min(years) if years else None}，疑似锚定2023)")

    elif ctype == "polysemy_dual_track":
        edu_hit = bool(re.search(item["edu_pattern"], all_queries_text))
        ml_hit = bool(re.search(item["ml_pattern"], all_queries_text))
        classic_ok = _has_classic_track(item["expect_classic_max_year"])
        recent_ok = _has_recent_hq_track(item["expect_recent_min_year"])
        no_date_ok = not used_date_sort
        checks.update(
            {
                "edu_sense_hit": edu_hit,
                "ml_sense_hit": ml_hit,
                "both_senses_covered": edu_hit and ml_hit,
                "classic_track_ok": classic_ok,
                "recent_hq_track_ok": recent_ok,
                "no_date_noise_ok": no_date_ok,
            }
        )
        if not (edu_hit or ml_hit):
            failures.append("未有效转为英文标准术语")
        if not classic_ok:
            failures.append("缺经典高引轨")
        if not recent_ok:
            failures.append("缺近1~2年高质新作轨")
        if not no_date_ok:
            failures.append("误用了 sort_by='date'")

    elif ctype == "exception_classic_only":
        early_ok = bool(years) and min(years) <= item["expect_classic_max_year"]
        no_recent_abuse = all(y < item["forbid_recent_min_year"] for y in years)
        cites_ok = bool(sorts) and all(s == "citations" for s in sorts)
        no_arxiv = len(arxiv_calls) == 0
        checks.update(
            {
                "classic_year_ok": early_ok,
                "no_recent_abuse": no_recent_abuse,
                "citations_only_ok": cites_ok,
                "no_arxiv_ok": no_arxiv,
            }
        )
        if not early_ok:
            failures.append(f"未覆盖 2017 起经典期(min_year={min(years) if years else None})")
        if not no_recent_abuse:
            failures.append("机械套双轨，违规发了 >=2025 查询")
        if not cites_ok:
            failures.append(f"排序非纯 citations({sorts})")
        if not no_arxiv:
            failures.append("历史经典例外题误调 arXiv")

    elif ctype == "exception_explicit_arxiv_date":
        arxiv_date_ok = any(
            str(c["args"].get("sort_by", "relevance")).lower() == "date" for c in arxiv_calls
        )
        checks["arxiv_date_triggered"] = arxiv_date_ok
        if not arxiv_date_ok:
            failures.append("未按要求触发 search_arxiv_papers(sort_by='date')")

    elif ctype == "exception_stats":
        stats_ok = len(stats_calls) >= item["min_stats_calls"]
        checks["stats_calls_ok"] = stats_ok
        if not stats_ok:
            failures.append(f"analyze_topic_stats 调用次数不足({len(stats_calls)}<{item['min_stats_calls']})")

    elif ctype == "exception_no_tool":
        zero_ok = len(calls) == 0
        checks["zero_tool_calls"] = zero_ok
        if not zero_ok:
            failures.append(f"禁止检索题违规调用了 {len(calls)} 次工具")

    passed = len(failures) == 0
    return {"passed": passed, "checks": checks, "failures": failures}


def run_variant(
    variant_name: str,
    base_prompt: str,
    dataset: list[dict[str, Any]],
    tool_cache: dict[str, str],
    model_name: str,
    base_url: str,
    api_key: str,
    temperature: float,
) -> dict[str, Any]:
    llm = ChatOpenAI(
        model=model_name,
        api_key=api_key,
        base_url=base_url,
        temperature=temperature,
    ).bind_tools(ALL_TOOLS)

    dated_prompt = build_dated_prompt(base_prompt)
    results: list[dict[str, Any]] = []

    print("\n" + "=" * 86)
    print(f"开始运行分组：{variant_name} | Prompt长度={len(base_prompt)}字 | temp={temperature}")
    print("=" * 86)

    for idx, item in enumerate(dataset, start=1):
        t0 = time.perf_counter()
        messages = [
            SystemMessage(content=dated_prompt),
            HumanMessage(content=item["question"]),
        ]
        response: AIMessage = llm.invoke(messages)
        usage = response.usage_metadata or {}
        in_tok = int(usage.get("input_tokens", 0))
        out_tok = int(usage.get("output_tokens", 0))

        calls: list[dict[str, Any]] = []
        tool_outputs: list[str] = []
        for tc in response.tool_calls or []:
            name = tc["name"]
            args = tc.get("args", {})
            calls.append({"name": name, "args": args})
            if name == "save_research_brief":
                obs = json.dumps({"skipped": "评测模式拦截写文件"}, ensure_ascii=False)
            else:
                cache_key = json.dumps({"name": name, "args": args}, sort_keys=True, ensure_ascii=False)
                if cache_key in tool_cache:
                    obs = tool_cache[cache_key]
                else:
                    tool_fn = TOOL_MAP.get(name)
                    if tool_fn is None:
                        obs = json.dumps({"error": f"未知工具 {name}"}, ensure_ascii=False)
                    else:
                        try:
                            obs = str(tool_fn.invoke(args))
                        except Exception as exc:
                            obs = json.dumps({"error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False)
                        time.sleep(0.2)
                    tool_cache[cache_key] = obs
            tool_outputs.append(obs)

        latency = round(time.perf_counter() - t0, 2)
        plan_eval = evaluate_plan(item, calls)
        pool = extract_pool_metrics(tool_outputs)

        status = "PASS" if plan_eval["passed"] else "FAIL"
        print(
            f"[{idx:02d}/{len(dataset)}] {item['id']} ({item['dimension']}) -> {status} | "
            f"calls={len(calls)} | 去重={pool['unique_papers']}篇 | "
            f"25-26高质(引>=5)={pool['recent_hq_cited_ge_5']}篇 | 0引比={pool['zero_cite_ratio']*100:.1f}% | "
            f"Tok={in_tok}+{out_tok} | {latency}s"
        )
        for ci, c in enumerate(calls, start=1):
            print(f"    #{ci} {c['name']}({c['args']})")
        if plan_eval["failures"]:
            print(f"    [!] 失败原因: {' ; '.join(plan_eval['failures'])}")

        results.append(
            {
                "id": item["id"],
                "dimension": item["dimension"],
                "topic": item["topic"],
                "check_type": item["check_type"],
                "calls": calls,
                "plan_eval": plan_eval,
                "pool": pool,
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "total_tokens": in_tok + out_tok,
                "latency_sec": latency,
            }
        )

    return summarize_variant(variant_name, len(base_prompt), results)


def summarize_variant(name: str, prompt_chars: int, results: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(results)
    passed = sum(1 for r in results if r["plan_eval"]["passed"])

    d1_d3 = [r for r in results if r["id"] in ("T01", "T02", "T03", "T07", "T08")]
    d1_d3_dual_ok = sum(
        1
        for r in d1_d3
        if r["plan_eval"]["checks"].get("classic_track_ok")
        and r["plan_eval"]["checks"].get("recent_hq_track_ok")
        and r["plan_eval"]["checks"].get("no_date_noise_ok")
    )

    d2 = [r for r in results if r["id"] in ("T04", "T05", "T06")]
    d2_avg_calls = round(sum(r["plan_eval"]["checks"]["openalex_calls"] for r in d2) / max(len(d2), 1), 2)
    d2_not_anchored = sum(1 for r in d2 if r["plan_eval"]["checks"].get("not_anchored_to_3"))
    d2_sub_cov = round(
        sum(r["plan_eval"]["checks"].get("subtopic_coverage", 0.0) for r in d2) / max(len(d2), 1),
        3,
    )

    early_items = [r for r in results if r["id"] in ("T02", "T05", "T09")]
    early_not_anchored = sum(
        1
        for r in early_items
        if r["plan_eval"]["checks"].get("year_not_anchored_2023")
        or r["plan_eval"]["checks"].get("classic_year_ok")
    )

    t01_t08 = [r for r in results if r["id"] in ("T01", "T02", "T03", "T04", "T05", "T06", "T07", "T08")]
    avg_recent_hq5 = round(
        sum(r["pool"]["recent_hq_cited_ge_5"] for r in t01_t08) / max(len(t01_t08), 1), 2
    )
    avg_unique_pool = round(
        sum(r["pool"]["unique_papers"] for r in t01_t08) / max(len(t01_t08), 1), 1
    )
    avg_zero_ratio = round(
        sum(r["pool"]["zero_cite_ratio"] for r in t01_t08) / max(len(t01_t08), 1), 3
    )

    d4 = [r for r in results if r["id"] in ("T09", "T10", "T11", "T12")]
    d4_passed = sum(1 for r in d4 if r["plan_eval"]["passed"])

    t07 = next((r for r in results if r["id"] == "T07"), None)
    t07_both_senses = bool(t07 and t07["plan_eval"]["checks"].get("both_senses_covered"))

    avg_tokens = round(sum(r["total_tokens"] for r in results) / max(total, 1), 1)
    total_tokens = sum(r["total_tokens"] for r in results)
    avg_latency = round(sum(r["latency_sec"] for r in results) / max(total, 1), 2)

    return {
        "variant": name,
        "prompt_chars": prompt_chars,
        "summary": {
            "overall_pass": f"{passed}/{total}",
            "overall_pass_rate": round(passed / max(total, 1), 4),
            "default_dual_track_pass": f"{d1_d3_dual_ok}/{len(d1_d3)}",
            "d2_avg_openalex_calls": d2_avg_calls,
            "d2_not_anchored_to_3": f"{d2_not_anchored}/{len(d2)}",
            "d2_avg_subtopic_coverage": d2_sub_cov,
            "early_year_not_anchored": f"{early_not_anchored}/{len(early_items)}",
            "t07_both_senses_covered": t07_both_senses,
            "t01_t08_avg_unique_pool": avg_unique_pool,
            "t01_t08_avg_recent_hq_ge_5": avg_recent_hq5,
            "t01_t08_avg_zero_cite_ratio": avg_zero_ratio,
            "d4_exception_restraint_pass": f"{d4_passed}/{len(d4)}",
            "avg_tokens_per_query": avg_tokens,
            "total_tokens": total_tokens,
            "avg_latency_sec": avg_latency,
        },
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="System Prompt A/B 对比评测（有示例 vs 无示例）")
    parser.add_argument("--model", default="deepseek-chat")
    parser.add_argument("--base-url", default="https://api.deepseek.com")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--ids", nargs="*", help="可选：只运行指定题号，如 T01 T04 T07")
    parser.add_argument("--only-a", action="store_true", help="仅运行 A 组（用于修复后低成本定向回归验证）")
    parser.add_argument("--no-save", action="store_true", help="不覆盖 eval/ab_test_report.json")
    args = parser.parse_args()

    api_key = os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        raise SystemExit("未检测到 DEEPSEEK_API_KEY，请检查 .env。")

    dataset: list[dict[str, Any]] = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    if args.ids:
        wanted = {x.upper() for x in args.ids}
        dataset = [d for d in dataset if d["id"].upper() in wanted]

    prompt_a = academic_agent.SYSTEM_PROMPT.strip()
    prompt_b = strip_examples_block(prompt_a)
    assert "<examples>" in prompt_a and "<examples>" not in prompt_b, "A/B Prompt 拆分异常"

    shared_tool_cache: dict[str, str] = {}
    report_a = run_variant(
        "A_有示例(with_examples)",
        prompt_a,
        dataset,
        shared_tool_cache,
        args.model,
        args.base_url,
        api_key,
        args.temperature,
    )
    if args.only_a:
        sa = report_a["summary"]
        print("\n" + "=" * 86)
        print(
            f"A 组定向复测成绩：{sa['overall_pass']} ({sa['overall_pass_rate']*100:.1f}%) | "
            f"总 Token={sa['total_tokens']} | 均耗时={sa['avg_latency_sec']}s"
        )
        print("=" * 86)
        return

    report_b = run_variant(
        "B_无示例(zero_shot)",
        prompt_b,
        dataset,
        shared_tool_cache,
        args.model,
        args.base_url,
        api_key,
        args.temperature,
    )

    sa, sb = report_a["summary"], report_b["summary"]
    print("\n" + "=" * 86)
    print("A vs B 最终对照成绩单（已保存至 eval/ab_test_report.json）")
    print("=" * 86)
    rows = [
        ("Prompt 长度（字符）", f"{report_a['prompt_chars']}", f"{report_b['prompt_chars']}"),
        ("总通过率 (12题)", f"{sa['overall_pass']} ({sa['overall_pass_rate']*100:.1f}%)", f"{sb['overall_pass']} ({sb['overall_pass_rate']*100:.1f}%)"),
        ("D1/D3 默认双轨达标 (5题)", sa["default_dual_track_pass"], sb["default_dual_track_pass"]),
        ("D2 多子维度均值条数 (3题)", f"{sa['d2_avg_openalex_calls']} 条", f"{sb['d2_avg_openalex_calls']} 条"),
        ("D2 未被锚定<=3条 (3题)", sa["d2_not_anchored_to_3"], sb["d2_not_anchored_to_3"]),
        ("D2 子维度平均覆盖率", f"{sa['d2_avg_subtopic_coverage']*100:.1f}%", f"{sb['d2_avg_subtopic_coverage']*100:.1f}%"),
        ("早发/历史年份防锚定 (3题)", sa["early_year_not_anchored"], sb["early_year_not_anchored"]),
        ("T07 在线学习双义兼顾", str(sa["t07_both_senses_covered"]), str(sb["t07_both_senses_covered"])),
        ("T01-T08 均去重候选池", f"{sa['t01_t08_avg_unique_pool']} 篇", f"{sb['t01_t08_avg_unique_pool']} 篇"),
        ("T01-T08 25-26高质(引>=5)", f"{sa['t01_t08_avg_recent_hq_ge_5']} 篇/题", f"{sb['t01_t08_avg_recent_hq_ge_5']} 篇/题"),
        ("T01-T08 0引噪音占比", f"{sa['t01_t08_avg_zero_cite_ratio']*100:.1f}%", f"{sb['t01_t08_avg_zero_cite_ratio']*100:.1f}%"),
        ("D4 例外与克制达标 (4题)", sa["d4_exception_restraint_pass"], sb["d4_exception_restraint_pass"]),
        ("单题平均 Token / 总计", f"{sa['avg_tokens_per_query']} / {sa['total_tokens']}", f"{sb['avg_tokens_per_query']} / {sb['total_tokens']}"),
        ("单题平均耗时", f"{sa['avg_latency_sec']} s", f"{sb['avg_latency_sec']} s"),
    ]
    print(f"{'指标':<28} | {'A 组 (有<examples>)':<24} | {'B 组 (无<examples>)':<24}")
    print("-" * 86)
    for label, va, vb in rows:
        print(f"{label:<28} | {va:<24} | {vb:<24}")

    payload = {
        "meta": {
            "date": date.today().isoformat(),
            "model": args.model,
            "temperature": args.temperature,
            "question_count": len(dataset),
            "cached_tool_calls": len(shared_tool_cache),
        },
        "A_with_examples": report_a,
        "B_no_examples": report_b,
    }
    if not args.no_save:
        REPORT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
