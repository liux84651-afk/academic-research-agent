"""
学术情报研究 Agent —— 轻量级自动化评测脚本 (eval/eval.py)

功能（确定性代码硬规则阅卷，零黑盒）：
1. 读取 eval_dataset.json 中的 10 道分级考题（L1~L4）
2. 无状态隔离地逐题运行 agent.py 的 LangGraph 流程图
3. 自动校验 4 项核心指标：
   - tool_ok      : 必选工具是否调用、禁用工具是否克制未调
   - doi_grounded : 回答里出现的每个 DOI 是否 100% 真实出现在 ToolMessage 中（抓编造幻觉！）
   - keyword_ok   : 是否命中关键要求/诚实拒答词
   - efficiency   : 轮次、耗时（秒）、总 Token 消耗
4. 终端打印清晰成绩单，并保存完整明细至 eval/eval_report.json

运行方式（在 my_agent 目录下）：
    uv run python eval/eval.py            # 硬规则 + 黄金讨论点 LLM-as-a-Judge 双轨评测
    uv run python eval/eval.py --no-judge # 仅跑确定性硬规则（零额外裁判 Token）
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

# 让脚本能直接 import 上一级目录的 agent.py
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_openai import ChatOpenAI

import agent as academic_agent

DATASET_PATH = Path(__file__).parent / "eval_dataset.json"
REPORT_PATH = Path(__file__).parent / "eval_report.json"

# 匹配常见 DOI 格式（仅限 ASCII 合法字符，排除中文标点、反引号与通配符 *）
DOI_PATTERN = re.compile(r"10\.\d{4,9}/[A-Za-z0-9._;()/:+-]+")

JUDGE_PROMPT_TEMPLATE = """你是一名严格、客观的学术情报评测裁判（LLM-as-a-Judge）。
请根据以下「用户问题」与「Agent 最终回答」，逐条判定回答是否充分覆盖了每一个「黄金标准讨论点」。

判定规则：
1. 语义匹配而非死板字面匹配：只要回答用中英文或同义表述充分覆盖了该讨论点，就判 `covered: true`；若仅一笔带过、表述含糊或未提及，判 `covered: false`。
2. 严禁放水，理由控制在 25 字以内，直接指出命中或缺失的关键内容。
3. 必须严格返回如下 JSON 格式，不要输出任何 Markdown 代码块或多余文字：
{{"items": [{{"point": "讨论点原文", "covered": true, "reason": "简短依据"}}]}}

【用户问题】
{question}

【Agent 最终回答】
{answer}

【黄金标准讨论点列表】
{points_text}
"""


def build_judge_llm(
    model_name: str = "deepseek-chat",
    base_url: str = "https://api.deepseek.com",
    api_key: str | None = None,
) -> ChatOpenAI:
    """初始化用于黄金标准讨论点评分的低温裁判模型（temperature=0 保证稳定性）。"""
    resolved_key = api_key or os.getenv("DEEPSEEK_API_KEY")
    if not resolved_key:
        raise ValueError("未检测到 DEEPSEEK_API_KEY，无法启动 LLM-as-a-Judge 裁判。")
    return ChatOpenAI(
        model=model_name,
        api_key=resolved_key,
        base_url=base_url,
        temperature=0.0,
    )


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    """容错解析裁判模型返回的 JSON（兼容偶发包裹 ```json 代码块的情况）。"""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        cleaned = cleaned[start : end + 1]
    return json.loads(cleaned)


def judge_golden_points(
    judge_llm: ChatOpenAI,
    question: str,
    answer: str,
    golden_points: list[str],
) -> dict[str, Any]:
    """使用 LLM-as-a-Judge 逐条检查回答是否充分覆盖 3~5 个黄金标准讨论点。"""
    if not golden_points:
        return {
            "total_points": 0,
            "covered_points": 0,
            "coverage_rate": None,
            "details": [],
        }

    points_text = "\n".join(f"{i}. {pt}" for i, pt in enumerate(golden_points, start=1))
    prompt = JUDGE_PROMPT_TEMPLATE.format(
        question=question,
        answer=answer,
        points_text=points_text,
    )

    try:
        resp = judge_llm.invoke([HumanMessage(content=prompt)])
        parsed = _extract_json_object(str(resp.content))
        items = parsed.get("items", [])
        details: list[dict[str, Any]] = []
        for idx, pt in enumerate(golden_points):
            matched = items[idx] if idx < len(items) and isinstance(items[idx], dict) else {}
            details.append(
                {
                    "point": pt,
                    "covered": bool(matched.get("covered", False)),
                    "reason": str(matched.get("reason", "")).strip(),
                }
            )
        covered_count = sum(1 for d in details if d["covered"])
        return {
            "total_points": len(golden_points),
            "covered_points": covered_count,
            "coverage_rate": round(covered_count / len(golden_points) * 100, 1),
            "details": details,
        }
    except Exception as exc:
        return {
            "total_points": len(golden_points),
            "covered_points": 0,
            "coverage_rate": None,
            "details": [],
            "error": f"LLM-as-a-Judge 解析失败：{type(exc).__name__}: {exc}",
        }


def _normalize_doi(doi: str) -> str:
    """统一转小写并去掉末尾残留标点（如括号、句号、反引号）。"""
    return doi.lower().rstrip(".,;:)]}>\"'`。")


def check_doi_grounding(answer: str, tool_outputs_text: str) -> dict[str, Any]:
    """核查回答中出现的所有 DOI 是否真实出现在本轮工具返回结果里。"""
    raw_dois: set[str] = set()
    for m in DOI_PATTERN.finditer(answer):
        # 跳过通配符示例（如 10.48550/arxiv.*）
        if answer[m.end():].startswith("*"):
            continue
        cleaned = _normalize_doi(m.group(0))
        if len(cleaned) > 10:
            raw_dois.add(cleaned)
    answer_dois = sorted(raw_dois)
    source_text_lower = tool_outputs_text.lower()

    ungrounded = [d for d in answer_dois if d not in source_text_lower]
    return {
        "answer_doi_count": len(answer_dois),
        "ungrounded_dois": ungrounded,
        "doi_grounded": len(ungrounded) == 0,
    }


def run_single_eval(
    app: Any,
    item: dict[str, Any],
    judge_llm: ChatOpenAI | None = None,
    recursion_limit: int = 16,
) -> dict[str, Any]:
    """无状态运行单道评测题，并执行确定性规则校验 + 黄金讨论点 LLM 评分。"""
    question = item["question"]
    t0 = time.perf_counter()
    final_state = app.invoke(
        {"messages": [HumanMessage(content=question)]},
        config={"recursion_limit": recursion_limit},
    )
    latency_sec = round(time.perf_counter() - t0, 2)

    messages = final_state["messages"]
    called_tools: list[str] = []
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
                called_tools.append(tc["name"])
        elif isinstance(msg, ToolMessage):
            tool_outputs.append(str(msg.content))
        elif isinstance(msg, HumanMessage) and msg.additional_kwargs.get("internal_verify"):
            verify_rewrites += 1

    answer = str(messages[-1].content) if messages else ""
    called_set = set(called_tools)

    # 1. 工具选型与克制检查
    missing_required = [t for t in item.get("required_tools", []) if t not in called_set]
    violated_forbidden = [t for t in item.get("forbidden_tools", []) if t in called_set]
    tool_ok = len(missing_required) == 0 and len(violated_forbidden) == 0

    # 2. DOI 真实性溯源检查（防幻觉）
    doi_check = check_doi_grounding(answer, "\n".join(tool_outputs))

    # 3. 关键词 / 口径 / 拒答词检查
    keywords = item.get("must_contain_any", [])
    answer_lower = answer.lower()
    keyword_ok = True if not keywords else any(k.lower() in answer_lower for k in keywords)

    # 4. 黄金标准讨论点评分（LLM-as-a-Judge）
    golden_points = item.get("golden_points", [])
    golden_eval = (
        judge_golden_points(judge_llm, question, answer, golden_points)
        if judge_llm is not None and golden_points
        else None
    )

    passed = tool_ok and doi_check["doi_grounded"] and keyword_ok

    return {
        "id": item["id"],
        "level": item["level"],
        "question": question,
        "passed": passed,
        "tool_ok": tool_ok,
        "doi_grounded": doi_check["doi_grounded"],
        "answer_doi_count": doi_check["answer_doi_count"],
        "ungrounded_dois": doi_check["ungrounded_dois"],
        "keyword_ok": keyword_ok,
        "golden_eval": golden_eval,
        "called_tools": called_tools,
        "missing_required": missing_required,
        "violated_forbidden": violated_forbidden,
        "step_count": step_count,
        "verify_rewrites": verify_rewrites,
        "latency_sec": latency_sec,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "answer_preview": answer[:300],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="学术情报 Agent 自动化评测（硬规则 + 黄金讨论点）")
    parser.add_argument("--no-judge", action="store_true", help="跳过 LLM-as-a-Judge 黄金讨论点评分")
    args = parser.parse_args()

    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    # 评测模式强制 use_memory=False，确保每道题完全无状态隔离
    app = academic_agent.build_agent(use_memory=False)
    judge_llm = None if args.no_judge else build_judge_llm()

    mode_label = "硬规则模式" if args.no_judge else "硬规则 + 黄金讨论点 LLM-as-a-Judge 双轨模式"
    print("=" * 72)
    print(f"开始自动化评测：共 {len(dataset)} 题（无状态隔离 | {mode_label}）")
    print("=" * 72)

    results: list[dict[str, Any]] = []
    for idx, item in enumerate(dataset, start=1):
        print(f"\n[{idx}/{len(dataset)}] {item['id']} ({item['level']}): {item['question']}")
        res = run_single_eval(app, item, judge_llm=judge_llm)
        results.append(res)
        status = "PASS" if res["passed"] else "FAIL"
        golden_str = ""
        if res.get("golden_eval") and res["golden_eval"].get("coverage_rate") is not None:
            ge = res["golden_eval"]
            golden_str = f" | 黄金讨论点={ge['covered_points']}/{ge['total_points']} ({ge['coverage_rate']}%)"
        print(
            f"  -> {status} | tool_ok={res['tool_ok']} | doi_grounded={res['doi_grounded']} "
            f"(DOIs={res['answer_doi_count']}) | keyword_ok={res['keyword_ok']}{golden_str} | "
            f"轮次={res['step_count']} | 耗时={res['latency_sec']}s | Tokens={res['total_tokens']}"
        )
        if res.get("golden_eval") and res["golden_eval"].get("details"):
            for d in res["golden_eval"]["details"]:
                mark = "✓" if d["covered"] else "✗"
                print(f"     [{mark}] {d['point']} —— {d['reason']}")
        if res["missing_required"]:
            print(f"     [缺失必选工具] {res['missing_required']}")
        if res["violated_forbidden"]:
            print(f"     [误调禁用工具] {res['violated_forbidden']}")
        if res["ungrounded_dois"]:
            print(f"     [疑似编造 DOI] {res['ungrounded_dois']}")

    n = len(results)
    pass_count = sum(r["passed"] for r in results)
    tool_ok_count = sum(r["tool_ok"] for r in results)
    doi_ok_count = sum(r["doi_grounded"] for r in results)
    avg_steps = round(sum(r["step_count"] for r in results) / n, 2)
    avg_latency = round(sum(r["latency_sec"] for r in results) / n, 2)
    avg_tokens = round(sum(r["total_tokens"] for r in results) / n, 1)

    total_gp = sum(
        r["golden_eval"]["total_points"]
        for r in results
        if r.get("golden_eval") and r["golden_eval"].get("coverage_rate") is not None
    )
    covered_gp = sum(
        r["golden_eval"]["covered_points"]
        for r in results
        if r.get("golden_eval") and r["golden_eval"].get("coverage_rate") is not None
    )
    golden_coverage_rate = round(covered_gp / total_gp * 100, 1) if total_gp > 0 else None

    summary = {
        "total_cases": n,
        "pass_rate": round(pass_count / n * 100, 1),
        "tool_accuracy": round(tool_ok_count / n * 100, 1),
        "doi_grounding_rate": round(doi_ok_count / n * 100, 1),
        "golden_points_covered": covered_gp,
        "golden_points_total": total_gp,
        "golden_coverage_rate": golden_coverage_rate,
        "avg_steps": avg_steps,
        "avg_latency_sec": avg_latency,
        "avg_total_tokens": avg_tokens,
    }

    REPORT_PATH.write_text(
        json.dumps({"summary": summary, "results": results}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 72)
    print("评测总成绩单（已保存至 eval/eval_report.json）")
    print("=" * 72)
    print(f"总体通过率       : {pass_count}/{n} ({summary['pass_rate']}%)")
    print(f"工具选型准确率   : {tool_ok_count}/{n} ({summary['tool_accuracy']}%)")
    print(f"DOI 真实溯源率   : {doi_ok_count}/{n} ({summary['doi_grounding_rate']}%)")
    if golden_coverage_rate is not None:
        print(f"黄金讨论点覆盖率 : {covered_gp}/{total_gp} ({golden_coverage_rate}%)")
    print(f"平均模型轮次     : {avg_steps} 轮")
    print(f"平均响应延迟     : {avg_latency} s")
    print(f"平均总 Token     : {avg_tokens}")


if __name__ == "__main__":
    main()
