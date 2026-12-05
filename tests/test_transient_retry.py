"""Model calls retry temporary Gemini outages (503) and nothing else."""

import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from agents import _with_transient_retry, is_transient_model_error, run_agent_stream


class Overloaded(Exception):
    code = 503


class QuotaExceeded(Exception):
    code = 429


def _event(text: str, partial: bool):
    return SimpleNamespace(
        error_code=None, error_message=None, partial=partial, usage_metadata=None,
        content=SimpleNamespace(parts=[SimpleNamespace(text=text, thought=False)]),
        is_final_response=lambda: not partial,
    )


class TransientRetryTests(unittest.TestCase):
    def test_classifies_outages_but_not_quota_or_bad_requests(self) -> None:
        self.assertTrue(is_transient_model_error(Overloaded()))
        self.assertTrue(is_transient_model_error(RuntimeError("UNAVAILABLE This model is currently experiencing high demand.")))
        self.assertFalse(is_transient_model_error(QuotaExceeded()))
        self.assertFalse(is_transient_model_error(ValueError("bad JSON")))

    def test_retries_until_success(self) -> None:
        attempt = AsyncMock(side_effect=[Overloaded(), Overloaded(), "ok"])
        with patch("agents.asyncio.sleep", new_callable=AsyncMock) as sleep:
            self.assertEqual(asyncio.run(_with_transient_retry(attempt)), "ok")
        self.assertEqual(attempt.await_count, 3)
        self.assertEqual(sleep.await_count, 2)

    def test_gives_up_after_the_last_wait(self) -> None:
        attempt = AsyncMock(side_effect=Overloaded())
        with patch("agents.asyncio.sleep", new_callable=AsyncMock), patch("agents.TRANSIENT_RETRY_DELAYS", (0, 0)):
            with self.assertRaises(Overloaded):
                asyncio.run(_with_transient_retry(attempt))
        self.assertEqual(attempt.await_count, 3)

    def test_other_errors_are_not_retried(self) -> None:
        attempt = AsyncMock(side_effect=QuotaExceeded())
        with patch("agents.asyncio.sleep", new_callable=AsyncMock):
            with self.assertRaises(QuotaExceeded):
                asyncio.run(_with_transient_retry(attempt))
        self.assertEqual(attempt.await_count, 1)

    def _stream(self, runs: list[list]) -> tuple[str, list[str]]:
        pending = iter(runs)

        class Runner:
            def __init__(self, **_kwargs):
                self.session_service = SimpleNamespace(create_session=AsyncMock())

            async def run_async(self, **_kwargs):
                for item in next(pending):
                    if isinstance(item, Exception):
                        raise item
                    yield item

        deltas: list[str] = []
        with patch("google.adk.runners.InMemoryRunner", Runner), patch("agents.asyncio.sleep", new_callable=AsyncMock):
            result = asyncio.run(run_agent_stream(SimpleNamespace(model=None), state={}, message="m",
                                                  on_text=lambda delta, _acc: deltas.append(delta)))
        return result, deltas

    def test_stream_retries_an_outage_before_any_text(self) -> None:
        result, deltas = self._stream([[Overloaded()], [_event("hello", True), _event("hello", False)]])
        self.assertEqual(result, "hello")
        self.assertEqual(deltas, ["hello"])

    def test_stream_does_not_replay_after_text_was_sent(self) -> None:
        with self.assertRaises(Overloaded):
            self._stream([[_event("hel", True), Overloaded()], [_event("hello", False)]])


if __name__ == "__main__":
    unittest.main()
