"""
学术情报研究 Agent —— 极简多会话科研工作台（支持公网限额部署）(app.py)

本地运行：
    uv run streamlit run app.py

公网部署（Streamlit Community Cloud）：
    - Main file path: app.py
    - Secrets 配置 DEEPSEEK_API_KEY（必填）、OPENALEX_API_KEY（推荐）、ADMIN_PASSCODE（可选）
    - 默认对公网访客启用每人每日 3 轮对话 + 75,000 Tokens 体验限额与全站每日安全熔断，
      支持访客填入自有 DeepSeek API Key 解锁不限轮次体验。
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any

# 兼容 ModelScope 创空间 studio-launcher 直接执行 `python app.py` 的启动方式：
# 检测到当前处于非 Streamlit Server 的 bare mode 时，自动以 `streamlit run` 监听 7860 端口。
if __name__ == "__main__" and os.environ.get("_ACADEMIC_AGENT_ST_BOOTSTRAPPED") != "1":
    try:
        from streamlit.runtime import exists as _st_runtime_exists

        _in_st_runtime = bool(_st_runtime_exists())
    except Exception:
        _in_st_runtime = False

    if not _in_st_runtime:
        _port = os.environ.get("PORT") or os.environ.get("MODELSCOPE_PORT") or "7860"
        _cmd = [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(Path(__file__).resolve()),
            f"--server.port={_port}",
            "--server.address=0.0.0.0",
            "--server.headless=true",
            "--server.enableCORS=false",
            "--server.enableXsrfProtection=false",
            "--browser.gatherUsageStats=false",
        ]
        os.environ["_ACADEMIC_AGENT_ST_BOOTSTRAPPED"] = "1"
        if os.name == "posix":
            os.execv(sys.executable, _cmd)
        raise SystemExit(subprocess.call(_cmd))

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage

import agent as academic_agent
from quota_guard import QuotaConfig, QuotaGuard, compute_visitor_fingerprint

ROOT_DIR = Path(__file__).resolve().parent
SESSIONS_PATH = ROOT_DIR / "chat_sessions.json"
EVAL_REPORT_PATH = ROOT_DIR / "eval" / "eval_report.json"
RETRIEVAL_REPORT_PATH = ROOT_DIR / "eval" / "retrieval_component_report.json"
EVAL_SCRIPT_PATH = ROOT_DIR / "eval" / "eval.py"
PRD_PATH = ROOT_DIR / "PRD.md"

# 后台策略默认参数（由研发统一控制，不向终端用户暴露技术滑块）
DEFAULT_MODEL = "deepseek-chat"
DEFAULT_TEMPERATURE = 0.2
DEFAULT_RECURSION_LIMIT = 16
DEFAULT_MAX_VERIFY_RETRIES = 2

VIEW_CHAT = "chat"
VIEW_PORTFOLIO = "portfolio"

SCENARIO_TAGS = {
    "文献进展调研": "帮我调研共享制造最新研究进展，给出真实 DOI 与趋势总结。",
    "主题定量对比": "对比 2023 年以来 Agentic RAG 和 Self-RAG 的匹配总篇数与高引代表作，附真实 DOI。",
    "高引经典速查": "帮我找 5 篇 2024 年以来 GraphRAG 方向引用最高的论文，附年份与真实 DOI。",
    "口径边界检验": "告诉我 2023 年以来 Agentic RAG 全部论文的精确平均引用量是多少？",
}

STARTER_PROMPTS = [
    "调研 2024 年以来 Agentic RAG 领域的最新进展与代表作",
    "对比 2023 年至今 GraphRAG 与 Self-RAG 的研究规模与高引论文",
    "帮我梳理共享制造（Shared Manufacturing）核心研究脉络并附 DOI",
    "列出 2025 年 Nature 上关于“量子纠缠养猫 Agent”的高引论文（防幻觉测试）",
]

st.set_page_config(
    page_title="学术情报助手",
    page_icon=":material/science:",
    layout="centered",
    initial_sidebar_state="expanded",
)


def _get_secret_or_env(key: str, default: str = "") -> str:
    """优先读取 Streamlit Secrets，其次读取环境变量（本地 .env）。"""
    try:
        if key in st.secrets:
            val = str(st.secrets[key]).strip()
            if val:
                return val
    except Exception:
        pass
    return os.getenv(key, default).strip()


def _get_int_setting(key: str, default: int) -> int:
    raw = _get_secret_or_env(key, str(default))
    try:
        parsed = int(raw)
        return parsed if parsed > 0 else default
    except ValueError:
        return default


def _sync_secrets_to_env() -> None:
    """将 Streamlit Cloud Secrets 同步至环境变量，供 agent.py / tools.py 透明读取。"""
    for env_key in ("DEEPSEEK_API_KEY", "OPENALEX_API_KEY", "OPENALEX_MAILTO"):
        if not os.getenv(env_key):
            secret_val = _get_secret_or_env(env_key)
            if secret_val:
                os.environ[env_key] = secret_val


_sync_secrets_to_env()

LOCAL_PERSIST_CHATS = _get_secret_or_env("LOCAL_PERSIST_CHATS", "0") == "1"
ADMIN_PASSCODE = _get_secret_or_env("ADMIN_PASSCODE", "")


@st.cache_resource
def _get_quota_guard() -> QuotaGuard:
    """进程级共享额度守卫：防止刷新页面或跨标签页绕过单人 3 轮与全站熔断限制。"""
    config = QuotaConfig(
        max_turns_per_user=_get_int_setting("MAX_TURNS_PER_USER", 3),
        max_tokens_per_user=_get_int_setting("MAX_TOKENS_PER_USER", 75_000),
        daily_global_max_turns=_get_int_setting("DAILY_GLOBAL_MAX_TURNS", 60),
        daily_global_max_tokens=_get_int_setting("DAILY_GLOBAL_MAX_TOKENS", 1_200_000),
        max_prompt_chars=_get_int_setting("MAX_PROMPT_CHARS", 500),
    )
    return QuotaGuard(config=config)


def _load_saved_chats() -> dict[str, dict[str, Any]]:
    """仅在显式开启本地持久化时读取磁盘历史；公网多用户模式严格按会话隔离。"""
    if not LOCAL_PERSIST_CHATS or not SESSIONS_PATH.exists():
        return {}
    try:
        data = json.loads(SESSIONS_PATH.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
    except Exception:
        pass
    return {}


def _save_chats(chats: dict[str, dict[str, Any]]) -> None:
    if not LOCAL_PERSIST_CHATS:
        return
    non_empty = {cid: c for cid, c in chats.items() if c.get("messages")}
    SESSIONS_PATH.write_text(
        json.dumps(non_empty, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _init_session_state() -> None:
    if "chats" not in st.session_state:
        st.session_state.chats = _load_saved_chats()
    if "open_chat_id" not in st.session_state:
        new_id = f"chat_{uuid.uuid4().hex[:8]}"
        st.session_state.chats[new_id] = {"title": "", "updated_at": time.time(), "messages": []}
        st.session_state.open_chat_id = new_id
    st.session_state.setdefault("visitor_fallback_id", uuid.uuid4().hex)
    st.session_state.setdefault("active_view", VIEW_CHAT)
    st.session_state.setdefault("pending_prompt", None)
    st.session_state.setdefault("retry_last", False)
    st.session_state.setdefault("compiled_agent", None)
    st.session_state.setdefault("compiled_agent_key_sig", None)
    st.session_state.setdefault("byok_api_key", "")
    st.session_state.setdefault("is_admin", False)


def _get_visitor_id() -> str:
    try:
        ip_addr = getattr(st.context, "ip_address", None)
        headers = dict(st.context.headers) if "headers" in st.context else {}
    except Exception:
        ip_addr = None
        headers = {}
    return compute_visitor_fingerprint(
        ip_address=ip_addr,
        headers=headers,
        fallback_session_id=st.session_state.visitor_fallback_id,
    )


def _get_active_api_key() -> str:
    byok = str(st.session_state.get("byok_api_key", "")).strip()
    if byok:
        return byok
    return _get_secret_or_env("DEEPSEEK_API_KEY", "")


def _get_agent_instance(api_key: str) -> Any:
    key_sig = hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:12]
    if (
        st.session_state.compiled_agent is None
        or st.session_state.compiled_agent_key_sig != key_sig
    ):
        st.session_state.compiled_agent = academic_agent.build_agent(
            model_name=DEFAULT_MODEL,
            api_key=api_key,
            temperature=DEFAULT_TEMPERATURE,
            use_memory=True,
            max_verify_retries=DEFAULT_MAX_VERIFY_RETRIES,
        )
        st.session_state.compiled_agent_key_sig = key_sig
    return st.session_state.compiled_agent


def _format_chat_markdown(text: str) -> str:
    """温和降阶对话气泡内过大的 # / ## 标题，让长简报排版更克制舒适。"""
    lines: list[str] = []
    in_code_block = False
    for line in text.splitlines():
        if line.strip().startswith("```"):
            in_code_block = not in_code_block
            lines.append(line)
            continue
        if not in_code_block:
            match = re.match(r"^(#{1,3})\s+(.*)$", line)
            if match:
                hashes, title = match.groups()
                lines.append(f"{'#' * min(len(hashes) + 2, 6)} {title}")
                continue
        lines.append(line)
    return "\n".join(lines)


def _new_chat() -> None:
    st.session_state.active_view = VIEW_CHAT
    st.session_state.retry_last = False
    current = st.session_state.chats.get(st.session_state.open_chat_id)
    if current and not current.get("messages"):
        return
    new_id = f"chat_{uuid.uuid4().hex[:8]}"
    st.session_state.chats[new_id] = {"title": "", "updated_at": time.time(), "messages": []}
    st.session_state.open_chat_id = new_id


def _open_chat(chat_id: str) -> None:
    st.session_state.open_chat_id = chat_id
    st.session_state.active_view = VIEW_CHAT
    st.session_state.retry_last = False


def _switch_view(view: str) -> None:
    st.session_state.active_view = view


def _queue_prompt(prompt_text: str) -> None:
    st.session_state.active_view = VIEW_CHAT
    st.session_state.pending_prompt = prompt_text


def _trigger_retry() -> None:
    st.session_state.retry_last = True


def _clear_unlock() -> None:
    st.session_state.byok_api_key = ""
    st.session_state.is_admin = False
    st.session_state.compiled_agent = None
    st.session_state.compiled_agent_key_sig = None


def _render_compact_verification(trace: dict[str, Any], latency_sec: float) -> None:
    """极克制的单行折叠状态：平时不打扰阅读，点开可查看工具轨迹与核验 DOI。"""
    doi_count = len(trace.get("verified_dois", []))
    rewrites = trace.get("verify_rewrites", 0)
    passed = trace.get("citation_verified", True)
    tool_calls = trace.get("tool_calls", [])

    if passed and rewrites == 0:
        label = (
            f"已完成引用核查（{doi_count} 条真实 DOI · {latency_sec}s）"
            if doi_count > 0
            else f"已完成检索与核查（{latency_sec}s）"
        )
    elif passed and rewrites > 0:
        label = f"已拦截未溯源 DOI 并重写 {rewrites} 次（最终 {doi_count} 条真实 DOI · {latency_sec}s）"
    else:
        label = f"引用核查发现未溯源 DOI（{latency_sec}s）"

    with st.status(label, type="compact", state="complete" if passed else "error"):
        if tool_calls:
            for idx, tc in enumerate(tool_calls, start=1):
                with st.status(f"步骤 {idx} · {tc['name']}", type="step", state="complete"):
                    st.code(json.dumps(tc["args"], ensure_ascii=False, indent=2), language="json")
                    if tc.get("result_preview"):
                        st.caption(f"返回预览：{tc['result_preview']}")
        else:
            with st.status("未调用外部工具（直答或沿用会话记忆）", type="step", state="complete"):
                st.caption("本轮仅由模型推理完成。")

        with st.status(
            f"引用核查：{'通过' if passed else '告警'}（{doi_count} 条 DOI · {trace.get('total_tokens', 0)} Tokens）",
            type="step",
            state="complete" if passed else "error",
        ):
            if rewrites > 0:
                st.caption(f"拦截并打回重写 {rewrites} 次：{', '.join(trace.get('intercepted_dois', []))}")
            verified_dois = trace.get("verified_dois", [])
            if verified_dois:
                st.markdown("\n".join(f"- [{d}](https://doi.org/{d})" for d in verified_dois))
            else:
                st.caption("本轮回答未引用具体 DOI。")


_init_session_state()

quota_guard = _get_quota_guard()
visitor_id = _get_visitor_id()
is_unlimited = bool(st.session_state.is_admin or st.session_state.byok_api_key)
quota_status = quota_guard.get_status(visitor_id)
can_chat = is_unlimited or quota_status.allowed

chats: dict[str, dict[str, Any]] = st.session_state.chats
open_chat_id: str = st.session_state.open_chat_id
current_chat = chats.setdefault(open_chat_id, {"title": "", "updated_at": time.time(), "messages": []})
history: list[dict[str, Any]] = current_chat["messages"]

# ============================================================================
# 左侧边栏：新建调研 + 评测与架构 + 用量护栏卡片 + 最近历史对话
# ============================================================================
with st.sidebar:
    st.subheader("学术情报助手", icon=":material/science:")

    st.button(
        "新建调研",
        icon=":material/add_circle:",
        type="secondary",
        width="stretch",
        key="btn_new_chat",
        on_click=_new_chat,
    )

    with st.container(gap=None):
        st.button(
            "评测与架构",
            icon=":material/analytics:",
            type="secondary" if st.session_state.active_view == VIEW_PORTFOLIO else "tertiary",
            width="stretch",
            key="nav_portfolio",
            on_click=_switch_view,
            args=(VIEW_PORTFOLIO,),
        )

    st.space("small")

    # 访客免费额度卡片（每人限 3 轮 + Token 保护）
    with st.container(border=True):
        if st.session_state.is_admin:
            st.markdown(":green[:material/verified_user:] **管理员模式（不限轮次）**")
            st.button(
                "切回访客限额模式",
                type="tertiary",
                width="stretch",
                key="btn_exit_admin",
                on_click=_clear_unlock,
            )
        elif st.session_state.byok_api_key:
            st.markdown(":green[:material/verified:] **已启用自有 Key（不限轮次）**")
            st.caption("密钥仅存于本次浏览器会话，不会写入服务器。")
            st.button(
                "清除自有 Key",
                type="tertiary",
                width="stretch",
                key="btn_clear_byok",
                on_click=_clear_unlock,
            )
        else:
            used_turns = quota_status.user_turns
            max_turns = quota_status.max_user_turns
            ratio = min(used_turns / max(max_turns, 1), 1.0)
            st.progress(ratio, text=f"今日体验额度：{used_turns} / {max_turns} 轮")
            st.caption(
                f"Token 用量：{quota_status.user_tokens:,} / {quota_status.max_user_tokens:,}"
            )
            if not quota_status.allowed:
                st.caption(":red[免费体验额度已用完，可在下方填自有 Key 继续]")

    if not is_unlimited:
        with st.expander("使用自有 Key 解锁无限体验", icon=":material/key:"):
            with st.form("unlock_quota_form", border=False):
                byok_input = st.text_input(
                    "DeepSeek API Key",
                    type="password",
                    placeholder="sk-...",
                    help="仅保存在当前会话内存，不落盘，用于超出 3 轮后继续体验。",
                    key="input_byok_key",
                )
                admin_input = ""
                if ADMIN_PASSCODE:
                    admin_input = st.text_input(
                        "站主口令（可选）",
                        type="password",
                        placeholder="仅站主演示使用",
                        key="input_admin_pass",
                    )
                submitted_unlock = st.form_submit_button("确认解锁", width="stretch")

            if submitted_unlock:
                cleaned_admin = admin_input.strip()
                cleaned_byok = byok_input.strip()
                if ADMIN_PASSCODE and cleaned_admin and hmac.compare_digest(cleaned_admin, ADMIN_PASSCODE):
                    st.session_state.is_admin = True
                    st.rerun()
                elif cleaned_byok.startswith("sk-") and len(cleaned_byok) >= 12:
                    st.session_state.byok_api_key = cleaned_byok
                    st.rerun()
                else:
                    st.error("请输入有效的 DeepSeek API Key（以 sk- 开头）或正确的站主口令。")

    st.space("small")
    st.caption("最近")

    recent_items = [(cid, c) for cid, c in chats.items() if c.get("messages")]
    recent_items.sort(key=lambda kv: kv[1].get("updated_at", 0), reverse=True)

    if not recent_items:
        st.caption("暂无历史对话，发一条提问即可开始。")
    else:
        with st.container(gap=None):
            for cid, c in recent_items:
                raw_title = (c.get("title") or c["messages"][0]["content"]).strip()
                short_title = raw_title[:24] + ("…" if len(raw_title) > 24 else "")
                is_open = st.session_state.active_view == VIEW_CHAT and cid == open_chat_id
                st.button(
                    f"**{short_title}**" if is_open else short_title,
                    type="tertiary",
                    wrap=False,
                    width="stretch",
                    key=f"recent_{cid}",
                    on_click=_open_chat,
                    args=(cid,),
                )

active_view = st.session_state.active_view

# ============================================================================
# 页面 1：学术调研（清爽首屏 + 吸底输入框 + 3 轮体验限额）
# ============================================================================
if active_view == VIEW_CHAT:
    chat_placeholder = (
        f"今天帮你调研什么学术主题？（今日剩余 {quota_status.remaining_turns}/{quota_status.max_user_turns} 轮免费体验）"
        if not is_unlimited and can_chat
        else (
            "今天帮你调研什么学术主题？支持多轮追问..."
            if is_unlimited
            else "今日 3 轮免费体验额度已用完，可在左侧填入自有 DeepSeek Key 继续体验"
        )
    )
    typed_prompt = st.chat_input(
        chat_placeholder,
        max_chars=quota_guard.config.max_prompt_chars,
        disabled=not can_chat,
        submit_mode="stop",
        key="chat_prompt",
    )

    interrupted = bool(history) and history[-1]["role"] == "user"
    retrying = not typed_prompt and interrupted and st.session_state.pop("retry_last", False)

    prompt = typed_prompt
    if not prompt and st.session_state.pending_prompt:
        prompt = st.session_state.pending_prompt
        st.session_state.pending_prompt = None
    elif retrying:
        prompt = history[-1]["content"]

    # 空白首屏：居中大标题 + 场景胶囊 + 推荐问题列表
    if not history and not prompt:
        st.space("medium")
        st.title("学术情报助手，我帮你", text_alignment="center")
        st.caption(
            "OpenAlex + arXiv 双源检索 · Python 精确统计 · 每条 DOI 强制溯源核查",
            text_alignment="center",
        )
        st.space("small")

        if not can_chat:
            st.info(
                quota_status.reason_message,
                title="免费体验额度已达上限",
                icon=":material/info:",
            )
        else:
            tag_slot = st.empty()
            picked_tag = tag_slot.pills(
                "研究场景",
                list(SCENARIO_TAGS.keys()),
                label_visibility="collapsed",
                key=f"tags_{open_chat_id}",
            )
            if picked_tag:
                prompt = SCENARIO_TAGS[picked_tag]
                tag_slot.empty()

            if not prompt:
                st.space("small")
                with st.container(gap="small"):
                    for idx, starter in enumerate(STARTER_PROMPTS):
                        st.button(
                            f"{starter}  ↗",
                            type="secondary",
                            key=f"starter_{open_chat_id}_{idx}",
                            on_click=_queue_prompt,
                            args=(starter,),
                        )

    # 渲染当前对话历史
    for entry in history:
        with st.chat_message(entry["role"]):
            if entry["role"] == "assistant" and entry.get("trace"):
                _render_compact_verification(entry["trace"], entry["latency_sec"])
            display_text = (
                _format_chat_markdown(entry["content"])
                if entry["role"] == "assistant"
                else entry["content"]
            )
            st.markdown(display_text)

    if not prompt and history and not can_chat:
        st.info(
            quota_status.reason_message,
            title="免费体验额度已达上限",
            icon=":material/info:",
        )

    if not prompt and interrupted and can_chat:
        with st.chat_message("assistant"):
            st.caption("上一轮回复已中断。")
            st.button(
                "重新生成",
                icon=":material/refresh:",
                type="tertiary",
                on_click=_trigger_retry,
                key="btn_retry_last",
            )

    if prompt:
        # 服务端二次硬校验（不依赖浏览器端 max_chars / disabled）
        prompt = prompt.strip()
        if not prompt:
            st.stop()
        if len(prompt) > quota_guard.config.max_prompt_chars:
            st.error(
                f"单次提问请控制在 {quota_guard.config.max_prompt_chars} 字以内（当前 {len(prompt)} 字）。",
                title="输入超出长度限制",
            )
            st.stop()

        active_api_key = _get_active_api_key()
        if not active_api_key:
            st.error(
                "尚未检测到 DeepSeek API Key。请在 Streamlit Cloud Secrets 中配置 DEEPSEEK_API_KEY，或在左侧填入您自己的 Key。",
                title="未配置模型密钥",
            )
            st.stop()

        consumed_public_turn = False
        if not is_unlimited:
            granted, latest_status = quota_guard.try_consume_turn(visitor_id)
            if not granted:
                st.info(
                    latest_status.reason_message,
                    title="免费体验额度已达上限",
                    icon=":material/info:",
                )
                st.stop()
            consumed_public_turn = True

        if not current_chat.get("title"):
            current_chat["title"] = prompt
        current_chat["updated_at"] = time.time()

        if not retrying:
            history.append({"id": uuid.uuid4().hex, "role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

        with st.chat_message("assistant"):
            try:
                app_graph = _get_agent_instance(active_api_key)
                config = {
                    "configurable": {"thread_id": open_chat_id},
                    "recursion_limit": DEFAULT_RECURSION_LIMIT,
                }
                prev_snapshot = app_graph.get_state(config)
                existing_in_graph = (
                    prev_snapshot.values.get("messages", [])
                    if prev_snapshot and prev_snapshot.values
                    else []
                )
                prev_len = len(existing_in_graph)

                invoke_messages: list[Any] = []
                if prev_len == 0 and len(history) > 1:
                    for past in history[:-1]:
                        if past["role"] == "user":
                            invoke_messages.append(HumanMessage(content=past["content"]))
                        elif past["role"] == "assistant":
                            invoke_messages.append(AIMessage(content=past["content"]))
                invoke_messages.append(HumanMessage(content=prompt))

                stop_slot = st.empty()
                stop_slot.button(
                    "停止生成",
                    icon=":material/stop_circle:",
                    type="tertiary",
                    key=f"btn_stop_live_{open_chat_id}_{len(history)}",
                )

                with st.status(":shimmer[正在检索真实文献并核验引用...]", type="compact") as live:
                    live_progress = st.empty()

                    t0 = time.perf_counter()
                    msg_chunk_count = 0
                    live_step_idx = 0

                    for stream_mode, chunk in app_graph.stream(
                        {"messages": invoke_messages},
                        config=config,
                        stream_mode=["updates", "messages"],
                    ):
                        if stream_mode == "messages":
                            msg_chunk_count += 1
                            if msg_chunk_count % 12 == 0:
                                elapsed = round(time.perf_counter() - t0, 1)
                                live_progress.caption(f"模型思考与生成中…（已耗时 {elapsed}s）")
                        elif stream_mode == "updates" and isinstance(chunk, dict):
                            for node_name, node_update in chunk.items():
                                live_step_idx += 1
                                elapsed = round(time.perf_counter() - t0, 1)
                                if node_name == "agent":
                                    node_msgs = (node_update or {}).get("messages", [])
                                    ai_msg = node_msgs[-1] if node_msgs else None
                                    tc_names = [
                                        tc["name"] for tc in (getattr(ai_msg, "tool_calls", None) or [])
                                    ]
                                    step_label = (
                                        f"步骤 {live_step_idx} · 大模型规划调用：{', '.join(tc_names)}"
                                        if tc_names
                                        else f"步骤 {live_step_idx} · 大模型完成简报草稿（{elapsed}s）"
                                    )
                                    step_box = live.status(step_label, type="step", state="complete")
                                    if tc_names:
                                        step_box.caption(f"并行发出 {len(tc_names)} 次工具请求")
                                elif node_name == "tools":
                                    node_msgs = (node_update or {}).get("messages", [])
                                    step_box = live.status(
                                        f"步骤 {live_step_idx} · 工具返回 {len(node_msgs)} 组真实文献数据（{elapsed}s）",
                                        type="step",
                                        state="complete",
                                    )
                                    step_box.caption("已写入对话状态，交回大模型综合分析")
                                elif node_name == "verify_citations":
                                    node_msgs = (node_update or {}).get("messages", [])
                                    has_intercept = bool(node_msgs)
                                    step_box = live.status(
                                        f"步骤 {live_step_idx} · 强制引用核查："
                                        + ("拦截未溯源 DOI，打回重写" if has_intercept else "全部 DOI 溯源通过"),
                                        type="step",
                                        state="error" if has_intercept else "complete",
                                    )
                                    if has_intercept:
                                        step_box.caption("已触发自动重写回路")

                    latency_sec = round(time.perf_counter() - t0, 2)
                    live_progress.empty()
                    live.update(label=f"检索与核查完成（{latency_sec}s）", state="complete")

                stop_slot.empty()

                final_snapshot = app_graph.get_state(config)
                all_messages = (
                    final_snapshot.values.get("messages", [])
                    if final_snapshot and final_snapshot.values
                    else []
                )
                slice_start = prev_len if prev_len > 0 else max(len(invoke_messages) - 1, 0)
                turn_messages = all_messages[slice_start:]
                trace = academic_agent._summarize_trace(turn_messages, all_messages=all_messages)
                answer = str(all_messages[-1].content) if all_messages else ""

                if consumed_public_turn:
                    quota_guard.record_tokens(visitor_id, trace.get("total_tokens", 0))

                history.append(
                    {
                        "id": uuid.uuid4().hex,
                        "role": "assistant",
                        "content": answer,
                        "trace": trace,
                        "latency_sec": latency_sec,
                    }
                )
                current_chat["updated_at"] = time.time()
                _save_chats(chats)
                st.rerun()
            except Exception as exc:
                if consumed_public_turn:
                    quota_guard.refund_turn(visitor_id)
                err_msg = f"运行失败（{type(exc).__name__}）：请检查模型密钥或网络状态后重试。"
                st.error(err_msg)
                history.append({"id": uuid.uuid4().hex, "role": "assistant", "content": err_msg})
                _save_chats(chats)

# ============================================================================
# 页面 2：评测与架构（公开只读展示，不消耗访客额度）
# ============================================================================
elif active_view == VIEW_PORTFOLIO:
    st.header("项目评测与架构说明", icon=":material/analytics:")
    st.caption("汇总本系统的双轨自动化评测基线、V1→V4 真实迭代战绩与 LangGraph 架构说明。")

    sub_view = (
        st.segmented_control(
            "查看内容",
            options=["评测看板", "策略迭代战绩", "架构与 PRD"],
            default="评测看板",
            label_visibility="collapsed",
            key="portfolio_sub_view",
        )
        or "评测看板"
    )

    if sub_view == "评测看板":
        col_h, col_b = st.columns([3, 1], vertical_alignment="bottom")
        with col_h:
            st.subheader("10 题分层端到端防幻觉评测（L1~L4 无状态隔离）")
        run_eval_clicked = False
        if st.session_state.is_admin or LOCAL_PERSIST_CHATS:
            with col_b:
                run_eval_clicked = st.button(
                    "重新运行评测",
                    icon=":material/play_arrow:",
                    width="stretch",
                    key="btn_run_eval",
                )

        if run_eval_clicked:
            with st.spinner("正在运行 10 题自动化评测（约需 1~2 分钟）..."):
                proc = subprocess.run(
                    [sys.executable, str(EVAL_SCRIPT_PATH)],
                    cwd=str(ROOT_DIR),
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                )
            if proc.returncode == 0:
                st.success("评测完成，结果已刷新。")
            else:
                st.error("评测运行失败。")
                st.code(proc.stderr or proc.stdout)

        if EVAL_REPORT_PATH.exists():
            report = json.loads(EVAL_REPORT_PATH.read_text(encoding="utf-8"))
            summary = report.get("summary", {})
            results = report.get("results", [])

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("总体通过率", f"{summary.get('pass_rate', 0)}%", border=True)
            c2.metric("工具准确率", f"{summary.get('tool_accuracy', 0)}%", border=True)
            c3.metric("DOI 溯源率", f"{summary.get('doi_grounding_rate', 0)}%", border=True)
            c4.metric("平均耗时", f"{summary.get('avg_latency_sec', 0)} s", border=True)

            total_dois = sum(r.get("answer_doi_count", 0) for r in results)
            st.caption(
                f"共 {summary.get('total_cases', len(results))} 题 · 平均 {summary.get('avg_steps', 0)} 轮 · "
                f"平均 {summary.get('avg_total_tokens', 0)} Tokens · 累计核验 {total_dois} 条 DOI"
            )

            table_rows = [
                {
                    "题号": r["id"],
                    "分层": r["level"],
                    "结果": "PASS" if r["passed"] else "FAIL",
                    "工具": "通过" if r["tool_ok"] else "失败",
                    "DOI 溯源": "通过" if r["doi_grounded"] else "失败",
                    "DOI 数": r.get("answer_doi_count", 0),
                    "耗时(s)": r.get("latency_sec", 0),
                    "总 Token": r.get("total_tokens", 0),
                    "题目": r["question"],
                }
                for r in results
            ]
            st.dataframe(
                table_rows,
                width="stretch",
                hide_index=True,
                alt="10 题分层端到端自动化评测明细表，全部 10 题均通过工具选型与 DOI 溯源校验",
            )
        else:
            st.caption("尚未生成 `eval/eval_report.json`。")

        if RETRIEVAL_REPORT_PATH.exists():
            st.space("small")
            st.subheader("检索模块专项评测（10 主题 × 8 篇核心论文 = 80 篇）")
            ret_data = json.loads(RETRIEVAL_REPORT_PATH.read_text(encoding="utf-8"))
            ret_summary = ret_data.get("summary", {})
            r1, r2, r3, r4 = st.columns(4)
            r1.metric("核心论文总召回率", f"{ret_summary.get('retrieval_recall', 0)}%", border=True)
            r2.metric("主题达标率 (≥75%)", f"{ret_summary.get('topic_pass_rate', 0)}%", border=True)
            r3.metric("全量评测总 Token", f"{ret_summary.get('total_tokens_all_topics', 0):,}", border=True)
            r4.metric("平均耗时", f"{ret_summary.get('avg_latency_sec', 0)} s", border=True)

    elif sub_view == "策略迭代战绩":
        st.subheader("V1 → V4 真实迭代对比")
        st.markdown(
            """
            | 阶段 | 发现的 Bad Case | 策略 / 工程改造 | 量化收益 |
            | :--- | :--- | :--- | :--- |
            | **V1 → V2 异常止损** | 遇 OpenAlex 429 盲目重试 6 轮、烧掉 11,036 Tokens | 工具返回结构化 `rate_limit` + `stop_retrying: true` 并自动切换 arXiv 备用源 | 轮次 **6→2 (↓66.7%)** · 耗时 **↓59.3%** · Token **↓69.8%** |
            | **V2 → V3 布尔降噪** | 裸词匹配 28,497 篇、被 *shift-share* 污染 | `title_and_abstract.search` + 首轮学术术语 `OR` + 双引号短语 | 噪声池 **28,497→626 篇 (↓97.8%)**，定量统计恢复可用 |
            | **V3 评估器纠偏** | 首轮 10 题评测假阳性误判（40%） | Error Analysis 定位正则黏连中文标点/反引号/通配符并修复 | 拿到真实基线：**10/10 通过、56/56 DOI 零编造** |
            | **V3.1 混合编排** | 纯 Prompt 约束长对话下仍存在幻觉风险 | LangGraph 新增确定性 `verify_citations` 强制核查与自动重写回路 | Workflow 包裹 Agent，累计 **253/253 真实 DOI 零编造** |
            | **V3 → V4 检索调优** | 80 篇核心论文召回基线 71.2%，存在词形写死与限定词过窄 | 提炼通用词形/缩写解耦原则 + 新增 `search_field="title"` 开关与 `limit=15` | 召回率 **71.2% → 83.8% (+12.6%)** · 达标率 **60% → 90%** · 单次评测 Token **↓92.6%** |
            """
        )

    elif sub_view == "架构与 PRD":
        st.subheader("LangGraph 混合编排图")
        try:
            demo_graph = academic_agent.build_agent(api_key="diagram-preview-only", use_memory=False)
            st.code(demo_graph.get_graph().draw_mermaid(), language="mermaid")
        except Exception as exc:
            st.caption(f"图结构加载失败：{exc}")

        if PRD_PATH.exists():
            st.markdown(PRD_PATH.read_text(encoding="utf-8"))
        else:
            st.caption("未找到 PRD.md 文件。")
