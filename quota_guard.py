"""
公网体验版用量与限流护栏 (quota_guard.py)

为部署到公网的学术情报 Agent 提供多层额度保护：
1. 单访客每日对话轮次上限（默认 15 轮）——基于访客指纹（IP + UA 哈希），刷新网页或新建对话不重置；
2. 单访客每日 Token 总量上限（默认 375,000 Tokens）——防止长文本单轮刷爆额度；
3. 全站每日总轮次 / 总 Token 安全熔断——防止异常流量消耗站主 API 余额；
4. 线程安全原子预占（try_consume_turn）+ 实耗记账（record_tokens）+ 失败退还（refund_turn）。
"""

from __future__ import annotations

import hashlib
import threading
from dataclasses import dataclass
from datetime import date
from typing import Any


@dataclass(frozen=True)
class QuotaConfig:
    max_turns_per_user: int = 15
    max_tokens_per_user: int = 375_000
    daily_global_max_turns: int = 300
    daily_global_max_tokens: int = 6_000_000
    max_prompt_chars: int = 500


@dataclass(frozen=True)
class QuotaStatus:
    allowed: bool
    reason_code: str  # "ok" | "user_turns" | "user_tokens" | "global_turns" | "global_tokens"
    reason_message: str
    user_turns: int
    max_user_turns: int
    user_tokens: int
    max_user_tokens: int
    global_turns: int
    max_global_turns: int
    global_tokens: int
    max_global_tokens: int

    @property
    def remaining_turns(self) -> int:
        return max(self.max_user_turns - self.user_turns, 0)

    @property
    def remaining_tokens(self) -> int:
        return max(self.max_user_tokens - self.user_tokens, 0)


def compute_visitor_fingerprint(
    ip_address: str | None,
    headers: dict[str, Any] | None,
    fallback_session_id: str,
) -> str:
    """结合代理头真实 IP 与 User-Agent 生成不可逆短哈希，不落盘明文 IP。"""
    hdrs = {str(k).lower(): str(v) for k, v in (headers or {}).items()}
    forwarded = hdrs.get("x-forwarded-for", "").split(",")[0].strip()
    real_ip = (
        forwarded
        or hdrs.get("x-real-ip", "").strip()
        or (ip_address or "").strip()
    )
    user_agent = hdrs.get("user-agent", "").strip()

    if real_ip and real_ip not in {"127.0.0.1", "::1", "localhost"}:
        raw = f"ip:{real_ip}|ua:{user_agent[:120]}"
    elif user_agent:
        # 本地调试时区分不同浏览器，避免全部撞在 localhost 上无法测
        raw = f"local:{real_ip or 'loopback'}|ua:{user_agent[:120]}"
    else:
        raw = f"sess:{fallback_session_id}"

    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


class QuotaGuard:
    """进程内线程安全每日配额守卫（配合 @st.cache_resource 跨会话共享）。"""

    def __init__(self, config: QuotaConfig | None = None) -> None:
        self.config = config or QuotaConfig()
        self._lock = threading.Lock()
        self._day: str = date.today().isoformat()
        self._user_usage: dict[str, dict[str, int]] = {}
        self._global_turns: int = 0
        self._global_tokens: int = 0

    def _roll_day_if_needed(self) -> None:
        today = date.today().isoformat()
        if today != self._day:
            self._day = today
            self._user_usage.clear()
            self._global_turns = 0
            self._global_tokens = 0

    def _evaluate_unlocked(self, visitor_id: str) -> QuotaStatus:
        self._roll_day_if_needed()
        rec = self._user_usage.get(visitor_id, {"turns": 0, "tokens": 0})
        u_turns = rec["turns"]
        u_tokens = rec["tokens"]
        cfg = self.config

        if u_turns >= cfg.max_turns_per_user:
            return QuotaStatus(
                allowed=False,
                reason_code="user_turns",
                reason_message=(
                    f"您今日的免费体验额度（{cfg.max_turns_per_user}/{cfg.max_turns_per_user} 轮对话）已用完。"
                    "您可以继续浏览左侧「评测与架构」，或在侧边栏填入自己的 DeepSeek API Key 解锁不限轮次体验。"
                ),
                user_turns=u_turns,
                max_user_turns=cfg.max_turns_per_user,
                user_tokens=u_tokens,
                max_user_tokens=cfg.max_tokens_per_user,
                global_turns=self._global_turns,
                max_global_turns=cfg.daily_global_max_turns,
                global_tokens=self._global_tokens,
                max_global_tokens=cfg.daily_global_max_tokens,
            )

        if u_tokens >= cfg.max_tokens_per_user:
            return QuotaStatus(
                allowed=False,
                reason_code="user_tokens",
                reason_message=(
                    f"您今日的免费体验 Token 额度（{u_tokens:,} / {cfg.max_tokens_per_user:,}）已达上限。"
                    "可在左侧填入自己的 DeepSeek API Key 继续不限次使用。"
                ),
                user_turns=u_turns,
                max_user_turns=cfg.max_turns_per_user,
                user_tokens=u_tokens,
                max_user_tokens=cfg.max_tokens_per_user,
                global_turns=self._global_turns,
                max_global_turns=cfg.daily_global_max_turns,
                global_tokens=self._global_tokens,
                max_global_tokens=cfg.daily_global_max_tokens,
            )

        if self._global_turns >= cfg.daily_global_max_turns or self._global_tokens >= cfg.daily_global_max_tokens:
            return QuotaStatus(
                allowed=False,
                reason_code="global_turns" if self._global_turns >= cfg.daily_global_max_turns else "global_tokens",
                reason_message=(
                    "本站今日公共免费体验总额度已达保护上限（明日自动重置）。"
                    "您仍可浏览「评测与架构」完整成果，或在左侧填入自己的 DeepSeek API Key 立即体验。"
                ),
                user_turns=u_turns,
                max_user_turns=cfg.max_turns_per_user,
                user_tokens=u_tokens,
                max_user_tokens=cfg.max_tokens_per_user,
                global_turns=self._global_turns,
                max_global_turns=cfg.daily_global_max_turns,
                global_tokens=self._global_tokens,
                max_global_tokens=cfg.daily_global_max_tokens,
            )

        return QuotaStatus(
            allowed=True,
            reason_code="ok",
            reason_message="",
            user_turns=u_turns,
            max_user_turns=cfg.max_turns_per_user,
            user_tokens=u_tokens,
            max_user_tokens=cfg.max_tokens_per_user,
            global_turns=self._global_turns,
            max_global_turns=cfg.daily_global_max_turns,
            global_tokens=self._global_tokens,
            max_global_tokens=cfg.daily_global_max_tokens,
        )

    def get_status(self, visitor_id: str) -> QuotaStatus:
        with self._lock:
            return self._evaluate_unlocked(visitor_id)

    def try_consume_turn(self, visitor_id: str) -> tuple[bool, QuotaStatus]:
        """原子校验并预占 1 轮额度，防止并发多标签页绕过每日轮次限制。

        返回 (granted, status)：granted=True 表示本轮放行，status 为扣减后的最新额度状态。
        """
        with self._lock:
            status = self._evaluate_unlocked(visitor_id)
            if not status.allowed:
                return False, status
            rec = self._user_usage.setdefault(visitor_id, {"turns": 0, "tokens": 0})
            rec["turns"] += 1
            self._global_turns += 1
            return True, self._evaluate_unlocked(visitor_id)

    def record_tokens(self, visitor_id: str, total_tokens: int) -> QuotaStatus:
        """本轮完成后记录真实消耗的 Token 数。"""
        tokens = max(int(total_tokens or 0), 0)
        with self._lock:
            self._roll_day_if_needed()
            rec = self._user_usage.setdefault(visitor_id, {"turns": 0, "tokens": 0})
            rec["tokens"] += tokens
            self._global_tokens += tokens
            return self._evaluate_unlocked(visitor_id)

    def refund_turn(self, visitor_id: str) -> None:
        """若在发出有效模型回复前因网络/鉴权报错失败，退还该次预占轮次。"""
        with self._lock:
            self._roll_day_if_needed()
            rec = self._user_usage.get(visitor_id)
            if rec and rec["turns"] > 0:
                rec["turns"] -= 1
            if self._global_turns > 0:
                self._global_turns -= 1
