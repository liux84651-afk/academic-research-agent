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
    uv run python eval/eval.py
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path
from typing import Any

# 让脚本能直接 import 上一级目录的 agent.py
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

import agent as academic_agent

DATASET_PATH = Path(__file__).parent / "eval_dataset.json"
REPORT_PATH = Path(__file__).parent / "eval_report.json"

# 匹配常见 DOI 格式（仅限 ASCII 合法字符，排除中文标点、反引号与通配符 *）
DOI_PATTERN = re.compile(r"10\.\d{4,9}/[A-Za-z0-9._;()/:+-]+")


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


def run_single_eval(app: Any, item: dict[str, Any], recursion_limit: int = 16) -> dict[str, Any]:
    """无状态运行单道评测题，并执行全部确定性规则校验。"""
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
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    # 评测模式强制 use_memory=False，确保每道题完全无状态隔离
    app = academic_agent.build_agent(use_memory=False)

    print("=" * 72)
    print(f"开始自动化评测：共 {len(dataset)} 题（无状态隔离模式）")
    print("=" * 72)

    results: list[dict[str, Any]] = []
    for idx, item in enumerate(dataset, start=1):
        print(f"\n[{idx}/{len(dataset)}] {item['id']} ({item['level']}): {item['question']}")
        res = run_single_eval(app, item)
        results.append(res)
        status = "PASS" if res["passed"] else "FAIL"
        print(
            f"  -> {status} | tool_ok={res['tool_ok']} | doi_grounded={res['doi_grounded']} "
            f"(DOIs={res['answer_doi_count']}) | keyword_ok={res['keyword_ok']} | "
            f"轮次={res['step_count']} | 耗时={res['latency_sec']}s | Tokens={res['total_tokens']}"
        )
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

    summary = {
        "total_cases": n,
        "pass_rate": round(pass_count / n * 100, 1),
        "tool_accuracy": round(tool_ok_count / n * 100, 1),
        "doi_grounding_rate": round(doi_ok_count / n * 100, 1),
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
    print(f"平均模型轮次     : {avg_steps} 轮")
    print(f"平均响应延迟     : {avg_latency} s")
    print(f"平均总 Token     : {avg_tokens}")


if __name__ == "__main__":
    main()
