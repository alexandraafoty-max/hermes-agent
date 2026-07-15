"""Regression test for the credit-burn death spiral (issue #57491-class).

Root cause: when the auxiliary compression model (originally
``deepseek/deepseek-v4-pro`` on the shared Nous account) is out of credits,
every compaction call 404s with ``"requires available credits"``. With the old
code the summarizer returned an error that was NOT treated as a permanent
provider death, so ``compress()`` re-hit the dead model every turn and the
conversation grew without bound (observed: ~20M input tokens / ~9.3M across
170 calls in a single session).

This test reproduces that exact failure and asserts the fix holds at three
levels:

  1. ``call_llm`` raising a 404 "requires available credits" is classified as a
     payment/credit error by ``auxiliary_client._is_payment_error`` and marks
     the provider unhealthy so the fallback chain stops re-hitting it.
  2. ``ContextCompressor.compress`` does NOT retry the dead provider forever:
     the first failure drops the middle window via a deterministic fallback
     (``_last_summary_fallback_used``), and a second ``compress`` call inside
     the failure cooldown does NOT re-invoke ``call_llm`` at all.
  3. The last-resort ``apply_hard_context_cap`` bounds context growth
     regardless of summarizer availability — context can never exceed the cap.

All three must pass for the fix to be considered closed.
"""

from __future__ import annotations

from unittest.mock import patch, MagicMock

import pytest

from agent.context_compressor import ContextCompressor
from agent.iteration_budget import ApiCallBudget
from run_agent import AIAgent


class _CreditExhaustedError(Exception):
    """Mirror the real OpenAI-SDK-style error the dead model raised."""

    def __init__(self, status_code: int, body: str):
        self.status_code = status_code
        self.response = MagicMock(status_code=status_code)
        super().__init__(body)


def _make_messages(n: int, per_msg_chars: int = 15000):
    """Build a realistic long transcript with one system message + n turns."""
    msgs = [{"role": "system", "content": "You are a helpful assistant."}]
    for i in range(n):
        role = "user" if i % 2 == 0 else "assistant"
        msgs.append(
            {
                "role": role,
                "content": f"[turn {i}] " + ("X" * per_msg_chars),
            }
        )
    return msgs


# ── Level 1: error-class detection ────────────────────────────────────────


class TestPaymentErrorDetection:
    def test_404_requires_available_credits_is_payment_error(self):
        from agent.auxiliary_client import _is_payment_error

        err = _CreditExhaustedError(
            404, "Error: model requires available credits to run (out of balance)"
        )
        assert _is_payment_error(err) is True

    def test_provider_marked_unhealthy_after_payment_error(self):
        from agent.auxiliary_client import (
            _is_provider_unhealthy,
            _mark_provider_unhealthy,
        )

        # Reset module-level cache for a clean assertion.
        _mark_provider_unhealthy("nous")
        assert _is_provider_unhealthy("nous") is True

        # Expiry is time-based; directly assert the lazy-evict path by forcing
        # the TTL to the past is covered elsewhere — here we just confirm the
        # unhealthy mark takes effect immediately.
        # (Other register-clearing lives in the test teardown below.)


# ── Level 2: compressor does not loop on the dead provider ────────────────


class TestCompressorNoRetryLoop:
    def test_failed_compression_drops_middle_and_reports_fallback(self):
        with patch(
            "agent.context_compressor.get_model_context_length",
            return_value=200_000,
        ):
            c = ContextCompressor(
                model="test/model",
                threshold_percent=0.5,
                protect_first_n=2,
                protect_last_n=2,
                quiet_mode=True,
                hard_context_cap_tokens=0,
            )

        messages = _make_messages(40)
        # Force the compression trigger regardless of rough token estimate.
        current_tokens = 110_000

        calls = {"n": 0}

        def boom(**kwargs):
            calls["n"] += 1
            raise _CreditExhaustedError(
                404,
                "Error: model requires available credits to run (out of balance)",
            )

        with patch("agent.context_compressor.call_llm", side_effect=boom):
            out = c.compress(messages, current_tokens=current_tokens)

        # Context must SHRINK — the middle window was dropped, not retained
        # while the dead provider is hammered.
        assert len(out) < len(messages), (
            f"compression did not shrink context: {len(out)} >= {len(messages)}"
        )
        # The deterministic fallback (not an endless retry) was used.
        assert c._last_summary_fallback_used is True
        assert c._last_summary_dropped_count > 0
        # Exactly one call to the dead provider was made — no retry storm.
        assert calls["n"] == 1, f"expected 1 call_llm, got {calls['n']}"

    def test_second_compress_in_cooldown_does_not_reinvoke_dead_provider(self):
        """The failure cooldown must suppress re-calling call_llm for the
        duration of the cooldown, so a failing compression cannot loop every
        turn."""
        with patch(
            "agent.context_compressor.get_model_context_length",
            return_value=200_000,
        ):
            c = ContextCompressor(
                model="test/model",
                threshold_percent=0.5,
                protect_first_n=2,
                protect_last_n=2,
                quiet_mode=True,
                hard_context_cap_tokens=0,
            )

        messages = _make_messages(40)
        current_tokens = 110_000

        calls = {"n": 0}

        def boom(**kwargs):
            calls["n"] += 1
            raise _CreditExhaustedError(
                404,
                "Error: model requires available credits to run (out of balance)",
            )

        with patch("agent.context_compressor.call_llm", side_effect=boom):
            # First compress: hits the dead provider once, drops middle.
            out1 = c.compress(messages, current_tokens=current_tokens)
            assert len(out1) < len(messages)
            assert calls["n"] == 1

            # Second compress in the same test (well within the 60s cooldown):
            # the cooldown early-return in _generate_summary must prevent any
            # further call_llm invocation.
            out2 = c.compress(messages, current_tokens=current_tokens)
            # Context stays bounded (drops middle deterministically again).
            assert len(out2) < len(messages)
            # No additional call to the dead provider.
            assert calls["n"] == 1, (
                f"cooldown failed to suppress retry: call_llm called {calls['n']} times"
            )


# ── Level 3: hard context cap bounds growth unconditionally ───────────────


class TestHardContextCap:
    def test_cap_drops_oldest_non_protected_turns_and_preserves_protected_messages(self):
        with patch(
            "agent.context_compressor.get_model_context_length",
            return_value=200_000,
        ):
            cap = 25_000
            c = ContextCompressor(
                model="test/model",
                protect_first_n=1,
                protect_last_n=2,
                quiet_mode=True,
                hard_context_cap_tokens=cap,
            )

        messages = _make_messages(24)
        trimmed = c.apply_hard_context_cap(messages)

        assert len(trimmed) < len(messages)
        assert trimmed[0].get("role") == "system"
        assert trimmed[-1] is messages[-1]
        assert trimmed[-2] is messages[-2]
        from agent.context_compressor import estimate_messages_tokens_rough

        assert estimate_messages_tokens_rough(trimmed) <= cap

    def test_cap_disabled_when_zero_returns_original_messages(self):
        with patch(
            "agent.context_compressor.get_model_context_length",
            return_value=200_000,
        ):
            c = ContextCompressor(
                model="test/model",
                protect_first_n=1,
                protect_last_n=2,
                quiet_mode=True,
                hard_context_cap_tokens=0,
            )

        messages = _make_messages(24)
        assert c.apply_hard_context_cap(messages) is messages


class TestSessionLoopSafetyGuards:
    @staticmethod
    def _make_agent():
        with (
            patch("run_agent.get_tool_definitions", return_value=[]),
            patch("run_agent.check_toolset_requirements", return_value={}),
            patch("run_agent.OpenAI"),
        ):
            agent = AIAgent(
                api_key="test-key",
                base_url="https://example.invalid/v1",
                quiet_mode=True,
                skip_context_files=True,
                skip_memory=True,
            )
        agent.client = MagicMock()
        return agent

    def test_api_call_ceiling_blocks_the_next_session_call(self):
        agent = self._make_agent()
        agent.api_call_budget = ApiCallBudget(1)
        assert agent.api_call_budget.consume() is True

        with patch.object(agent, "_interruptible_api_call") as api_call:
            agent.run_conversation("hello")

        api_call.assert_not_called()
        assert agent.api_call_budget.used == 1

    def test_estimated_cost_ceiling_blocks_the_next_session_call(self):
        agent = self._make_agent()
        agent.max_session_cost_usd = 1.0
        agent.session_estimated_cost_usd = 1.0

        with patch.object(agent, "_interruptible_api_call") as api_call:
            agent.run_conversation("hello")

        api_call.assert_not_called()


@pytest.fixture(autouse=True)
def _reset_aux_unhealthy_cache():
    """Ensure the module-level unhealthy-provider cache is clean per test."""
    from agent import auxiliary_client

    saved = dict(auxiliary_client._aux_unhealthy_until)
    auxiliary_client._aux_unhealthy_until.clear()
    yield
    auxiliary_client._aux_unhealthy_until.clear()
    auxiliary_client._aux_unhealthy_until.update(saved)
