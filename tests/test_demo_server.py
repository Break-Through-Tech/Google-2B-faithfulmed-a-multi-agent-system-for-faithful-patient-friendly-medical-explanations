"""Offline tests for the FastAPI demo server. Gemini and lookups are faked."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from agents.medical_lookup import MedicalLookup
from agents.production_pipeline import READABILITY_POST_VERIFIER
from demo import server
from demo.events import result_event
from evals.system_demo import (
    PIPELINE_IMPLEMENTATION_VERSION,
    POST_VERIFIER_PIPELINE_VERSION,
    SystemExample,
    run_system_example,
)

SOURCE = "The patient has a history of hypertension. Continue the current treatment plan."
FACTS = json.dumps([
    {"fact_id": "F-001", "fact_text": "The patient has a history of hypertension.", "fact_type": "diagnosis",
     "source_evidence": ["The patient has a history of hypertension."]},
])
OUTPUTS = {
    "Extractor": FACTS,
    "Simplifier": "PATIENT-FRIENDLY VERSION:\nYou have high blood pressure. It is not caused by stress.\n\nREVIEW FLAGS:\n- None.",
    "Refiner": "You have high blood pressure. Keep following your treatment plan.",
    "Readability": "You have high blood pressure. Keep following your treatment plan.",
}
EVALUATION = json.dumps({
    "status": "scored", "status_reason": "ok",
    "claims": [
        {"claim_id": "C1", "claim_span_id": "E001", "claim_text": "History of hypertension.",
         "classification": "supported", "clinically_meaningful": True, "source_span_ids": ["S001"], "reason": "Stated."},
        {"claim_id": "C2", "claim_span_id": "E002", "claim_text": "Continue the plan.",
         "classification": "supported", "clinically_meaningful": True, "source_span_ids": ["S002"], "reason": "Stated."},
    ],
})


def verdict(decision: str) -> str:
    return json.dumps({
        "overall_decision": decision,
        "explanation_accuracy": {"prediction": "yes" if decision == "accept" else "no", "reason": "brief"},
        "sentences": [],
        "unsupported_claims": [] if decision == "accept" else [{
            "draft_quote": "It is not caused by stress.", "issue_type": "unsupported", "source_quote": None,
            "instruction_to_refiner": "Remove the stress claim.",
        }],
        "omissions": [],
    })


async def _emit(text: str, on_text) -> str:
    accumulated = ""
    for start in range(0, len(text), 12):
        accumulated += text[start:start + 12]
        if on_text:
            on_text(text[start:start + 12], accumulated)
    return text


async def fake_agent_stream(agent, *, state, message, on_text=None) -> str:
    if agent.name == "FactualEvaluator":
        return await _emit(EVALUATION, on_text)
    return await _emit(OUTPUTS[agent.name], on_text)


def fake_verifier(decisions: list[str]):
    async def run(source_text, facts, draft, model, *, on_text=None, reference_definitions=None) -> str:
        return await _emit(verdict(decisions.pop(0)), on_text)
    return run


async def fake_agent_once(agent, *, state, message) -> str:
    return await fake_agent_stream(agent, state=state, message=message)


def faked_model(decisions: list[str]):
    return (
        patch("agents.production_pipeline.run_agent_stream", fake_agent_stream),
        patch("agents.factual_evaluator.run_agent_stream", fake_agent_stream),
        patch("agents.factual_evaluator.run_agent_once", fake_agent_once),
        patch("agents.production_pipeline.run_production_verifier", fake_verifier(decisions)),
        patch("agents.production_pipeline.MedicalLookup.from_env", MedicalLookup.disabled),
    )


def parse_sse(body: str) -> list[dict]:
    return [json.loads(block[6:]) for block in body.split("\n\n") if block.startswith("data: ")]


class DemoServerTests(unittest.TestCase):
    def test_live_run_streams_every_stage_and_the_scored_result(self) -> None:
        patches = faked_model(["revise", "accept"])
        with patches[0], patches[1], patches[2], patches[3], patches[4], \
                patch.dict(os.environ, {"GOOGLE_API_KEY": "test-only", "DEMO_LIVE": "1"}):
            response = TestClient(server.app).post("/api/run", json={"source_text": SOURCE})
        self.assertEqual(response.status_code, 200)
        events = parse_sse(response.text)
        types = [event["type"] for event in events]
        self.assertEqual(types[0], "run_started")
        self.assertEqual(types[-1], "done")
        completed = [event["stage"]["stage_id"] for event in events if event["type"] == "stage_completed"]
        # The final pipeline order: Readability runs after the Verifier/Refiner loop.
        self.assertEqual(completed, ["extractor", "umls_lookup", "simplifier",
                                     "verifier-1", "refiner-1", "verifier-2", "readability"])
        self.assertIn("stage_chunk", types)
        self.assertIn("evaluator_chunk", types)
        # Chunks carry only new text, so concatenating them rebuilds the output.
        simplifier = "".join(e["delta"] for e in events if e["type"] == "stage_chunk" and e["stage_id"] == "simplifier")
        self.assertEqual(simplifier, OUTPUTS["Simplifier"])
        started = next(e for e in events if e["type"] == "stage_started")
        self.assertNotIn("input", started["stage"])
        result = next(e for e in events if e["type"] == "result")
        self.assertEqual(result["pipeline_version"], POST_VERIFIER_PIPELINE_VERSION)
        self.assertEqual(result["pipeline_variant"], READABILITY_POST_VERIFIER)
        self.assertEqual(result["factual"]["factual_fidelity_estimate"], 100.0)
        self.assertEqual([c["source_span_ids"] for c in result["claims"]], [["S001"], ["S002"]])
        self.assertEqual([s["span_id"] for s in result["explanation_spans"]], ["E001", "E002"])
        self.assertIsNone(result["baseline"])  # pasted text has no single-agent baseline

    def test_replay_matches_the_live_event_contract(self) -> None:
        patches = faked_model(["accept"])
        with patches[0], patches[1], patches[2], patches[3], patches[4]:
            record = asyncio.run(run_system_example(
                SystemExample("Test", "scratch", "T1", SOURCE, {}, "test"), "model", "model",
                cache=None, persist=False,
            ))
        self.assertIsNone(record["factual_evaluator"]["error"])
        record["run_id"] = "replay-test"

        async def collect() -> list[dict]:
            return [json.loads(chunk[6:]) async for chunk in server.replay_events(record, speed=8)
                    if chunk.startswith("data: ")]

        events = asyncio.run(collect())
        self.assertEqual(events[0]["meta"]["mode"], "replay")
        self.assertFalse(events[0]["meta"]["umls_lookup"])  # the fake lookup has no UMLS key
        readability = "".join(e["delta"] for e in events if e.get("stage_id") == "readability")
        self.assertEqual(readability, OUTPUTS["Readability"])
        # Like a live run, a replayed stage is running until its output has streamed.
        started = [e["stage"] for e in events if e["type"] == "stage_started"]
        self.assertTrue(started)
        self.assertTrue(all(s["status"] == "running" and s["completed_at_utc"] is None for s in started))
        self.assertEqual(events[-2]["type"], "result")
        self.assertEqual(events[-1]["type"], "done")

    def test_live_run_uses_the_chosen_model_and_keeps_the_gemini_fact_check(self) -> None:
        seen: list[str] = []

        async def verifier(source_text, facts, draft, model, *, on_text=None, reference_definitions=None) -> str:
            seen.append(model)
            return await _emit(verdict("accept"), on_text)

        patches = faked_model([])
        with patches[0], patches[1], patches[2], patches[4], \
                patch("agents.production_pipeline.run_production_verifier", verifier), \
                patch.dict(os.environ, {"GOOGLE_API_KEY": "test-only", "DEMO_LIVE": "1"}):
            response = TestClient(server.app).post("/api/run", json={"source_text": SOURCE, "model": "gemma"})
        meta = parse_sse(response.text)[0]["meta"]
        self.assertEqual(meta["model"], "gemma-4-31b-it")
        self.assertEqual(meta["evaluator_model"], server.MODEL)
        self.assertEqual(seen, ["gemma-4-31b-it"])

    def test_live_run_rejects_unknown_or_unconfigured_models(self) -> None:
        with patch.dict(os.environ, {"GOOGLE_API_KEY": "test-only", "DEMO_LIVE": "1"}):
            os.environ.pop("GROQ_API_KEY", None)
            client = TestClient(server.app)
            self.assertEqual(client.post("/api/run", json={"source_text": SOURCE, "model": "nope"}).status_code, 422)
            refused = client.post("/api/run", json={"source_text": SOURCE, "model": "gpt_oss"})
            models = {m["key"]: m for m in client.get("/api/config").json()["models"]}
        self.assertEqual(refused.status_code, 503)
        self.assertIn("GROQ_API_KEY", refused.json()["detail"])
        self.assertFalse(models["gpt_oss"]["available"])
        self.assertTrue(models["gemma"]["available"])

    def test_live_run_is_refused_when_disabled(self) -> None:
        with patch.dict(os.environ, {"DEMO_LIVE": "0"}):
            response = TestClient(server.app).post("/api/run", json={"source_text": SOURCE})
        self.assertEqual(response.status_code, 503)

    def test_replays_list_only_the_current_pipeline_version(self) -> None:
        def record(run_id: str, version: str) -> dict:
            extractor = json.dumps({"patient_facts": [{"fact_id": "F-001"}, {"fact_id": "F-002"}], "lookup_terms": []})
            return {"run_id": run_id, "pipeline_version": version, "dataset": "PLABA", "example_id": "P1",
                    "final_explanation": "Text.", "source_text": SOURCE,
                    "pipeline_trace": {"stages": [{"agent": "Extractor"}], "results": {"extractor": extractor}}}

        server.saved_runs.cache_clear()
        try:
            with patch.object(server, "AppendOnlyRunCache") as cache:
                # The older version is newer in the file, so it would win without the version filter.
                cache.return_value.records.return_value = [
                    record("current", POST_VERIFIER_PIPELINE_VERSION), record("old", PIPELINE_IMPLEMENTATION_VERSION),
                ]
                runs = server.runs()
        finally:
            server.saved_runs.cache_clear()
        self.assertEqual([run["run_id"] for run in runs], ["current"])
        self.assertEqual(runs[0]["facts"], 2)
        self.assertEqual(cache.call_args.args, (server.DEMO_RUNS_PATH,))

    def test_featured_example_is_listed_first(self) -> None:
        def record(run_id: str, example_id: str, refiners: int) -> dict:
            return {"run_id": run_id, "pipeline_version": POST_VERIFIER_PIPELINE_VERSION, "dataset": "MTSamples",
                    "example_id": example_id, "final_explanation": "Text.", "source_text": SOURCE,
                    "pipeline_trace": {"stages": [{"agent": "Extractor"}] + [{"agent": "Refiner"}] * refiners, "results": {}}}

        server.saved_runs.cache_clear()
        try:
            with patch.object(server, "AppendOnlyRunCache") as cache, \
                    patch.object(server, "FEATURED_EXAMPLES", ("MTS_TEST_02",)):
                cache.return_value.records.return_value = [
                    record("busy", "MTS_TEST_05", 2), record("featured", "MTS_TEST_02", 1), record("plain", "MTS_TEST_01", 0),
                ]
                runs = server.runs()
        finally:
            server.saved_runs.cache_clear()
        self.assertEqual([run["run_id"] for run in runs], ["featured", "busy", "plain"])

    def test_result_carries_the_matching_single_agent_baseline(self) -> None:
        baseline = {
            "dataset": "MTSamples", "example_id": "MTS_TEST_02", "baseline_model": "gemini",
            "final_explanation": "Baseline text.",
            "readability_metrics": {"flesch_kincaid_grade": 10.0},
            "factual_metrics": {"factual_fidelity_estimate": 95.0},
            "factual_evaluator": {"parsed_output": {"claims": [
                {"claim_text": "Added.", "classification": "unsupported", "clinically_meaningful": True, "reason": "Not in report."},
                {"claim_text": "Fine.", "classification": "supported", "clinically_meaningful": True, "reason": "Matches."},
            ]}},
        }
        server.baseline_runs.cache_clear()
        try:
            with patch.object(server, "baseline_runs", return_value={("MTSamples", "MTS_TEST_02"): baseline}):
                found = server.baseline_for("MTSamples", "MTS_TEST_02")
                missing = server.baseline_for("PLABA", "MTS_TEST_02")
        finally:
            server.baseline_runs.cache_clear()
        self.assertIsNone(missing)
        self.assertEqual(found["explanation"], "Baseline text.")
        self.assertEqual(found["factual"]["factual_fidelity_estimate"], 95.0)
        self.assertEqual([c["claim_text"] for c in found["flagged_claims"]], ["Added."])

    def test_baseline_reparses_old_metrics_without_changing_the_saved_record(self) -> None:
        record = {
            "dataset": "MTSamples", "example_id": "M1", "source_text": SOURCE,
            "final_explanation": OUTPUTS["Readability"],
            "factual_metrics": {"factual_fidelity_estimate": 0.0},
            "factual_evaluator": {"raw_output": EVALUATION, "request": {}},
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "baseline.jsonl"
            original = json.dumps(record) + "\n"
            path.write_text(original)
            server.baseline_runs.cache_clear()
            try:
                with patch.object(server, "BASELINE_RUNS_PATH", path):
                    result = server.baseline_for("MTSamples", "M1")
                self.assertEqual(result["factual"]["factual_fidelity_estimate"], 100.0)
                self.assertEqual(result["factual"]["claims_assessed"], 2)
                self.assertEqual(path.read_text(), original)
            finally:
                server.baseline_runs.cache_clear()

    def test_source_spans_keep_the_report_layout(self) -> None:
        def layout(source: str) -> list[tuple[str | None, str | None]]:
            spans = result_event({"source_text": source})["source_spans"]
            return [(span.get("break"), span.get("heading")) for span in spans]

        # A one-line note gets a paragraph per ALL-CAPS section heading.
        self.assertEqual(
            layout("CHIEF COMPLAINT: Cough. HISTORY OF PRESENT ILLNESS: Two weeks. No fever. BP: 120/80."),
            [(None, "CHIEF COMPLAINT:"), ("paragraph", "HISTORY OF PRESENT ILLNESS:"), (None, None), (None, None)],
        )
        # Pasted text keeps its own line and paragraph breaks.
        self.assertEqual(
            layout("Title: Cough\nAbstract: First. Second.\n\nMethods: Third."),
            [(None, None), ("line", None), (None, None), ("paragraph", None)],
        )


if __name__ == "__main__":
    unittest.main()
