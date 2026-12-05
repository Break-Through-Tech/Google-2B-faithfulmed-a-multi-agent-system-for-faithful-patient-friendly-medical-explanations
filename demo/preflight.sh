#!/usr/bin/env bash
# Pre-demo check for the FaithfulMed demo server.
#   demo/preflight.sh          checks server, recorded runs, and a full replay (no API calls)
#   demo/preflight.sh --live   also runs one live pipeline on the shortest example (~4 min, uses quota)
# Start the server first, from the repo root:
#   .venv/bin/python -m uvicorn demo.server:app --port 8000

set -u
BASE="${DEMO_URL:-http://localhost:8000}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="$ROOT/.venv/bin/python"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
fail=0

ok()   { printf '  \033[32mOK\033[0m    %s\n' "$1"; }
bad()  { printf '  \033[31mFAIL\033[0m  %s\n' "$1"; fail=1; }

echo "FaithfulMed preflight against $BASE"

if [ "$(curl -s -o /dev/null -w '%{http_code}' "$BASE/")" = "200" ]; then
  ok "page loads"
else
  bad "server not responding. Start it: cd \"$ROOT\" && .venv/bin/python -m uvicorn demo.server:app --port 8000"
  exit 1
fi

curl -s "$BASE/api/config" > "$TMP/config.json"
curl -s "$BASE/api/runs" > "$TMP/runs.json"

"$PY" - "$TMP/config.json" "$TMP/runs.json" > "$TMP/ids.txt" <<'EOF' || fail=1
import json, sys
config = json.load(open(sys.argv[1]))
runs = json.load(open(sys.argv[2]))
runs = runs if isinstance(runs, list) else runs.get("runs", [])
live = config.get("live_available")
print(f"#   {'OK' if live else 'WARN'}  live mode {'available' if live else 'OFF (no GOOGLE_API_KEY?)'} on {config.get('model')}")
print(f"#   {'OK' if runs else 'FAIL'}  {len(runs)} recorded runs listed")
if not runs or runs[0]["example_id"] != "MTS_TEST_02":
    print("#   FAIL  MTS_TEST_02 is not first (preselected) in the Recorded list")
    sys.exit(1)
print("#   OK    MTS_TEST_02 is first and preselected")
print(f"MTS_TEST_02 {runs[0]['run_id']}")
EOF
grep '^#' "$TMP/ids.txt" | sed 's/^#//'

run_id="$(awk '$1=="MTS_TEST_02"{print $2}' "$TMP/ids.txt")"
if [ -n "$run_id" ]; then
  curl -s -N -m 120 "$BASE/api/replay/$run_id?speed=8" > "$TMP/replay.sse"
  "$PY" - "$TMP/replay.sse" <<'EOF' || fail=1
import json, sys
events = [json.loads(line[6:]) for line in open(sys.argv[1]) if line.startswith("data: ")]
stages = [(e.get("stage") or e).get("stage_id") for e in events if e["type"] == "stage_completed"]
result = next((e for e in events if e["type"] == "result"), None)
if not events or events[-1]["type"] != "done" or result is None:
    print("  FAIL  MTS_TEST_02 replay did not finish"); sys.exit(1)
if not stages or stages[-1] != "readability":
    print(f"  FAIL  Readability is not the last stage: {stages}"); sys.exit(1)
grade = result["readability"]["flesch_kincaid_grade"]
factual = result["factual"]
print(f"  OK    MTS_TEST_02 replay: {' > '.join(stages)}")
print(f"  OK    multi-agent: grade {grade:.1f}, {factual['supported_claims']}/{factual['claims_assessed']} claims supported")
baseline = result.get("baseline")
if not baseline:
    print("  FAIL  no single-agent baseline for the side-by-side comparison"); sys.exit(1)
print(f"  OK    single agent: grade {baseline['readability']['flesch_kincaid_grade']:.1f}, "
      f"{baseline['factual']['factual_fidelity_estimate']:.0f}% fidelity, {len(baseline['flagged_claims'])} flagged")
EOF
fi

if [ "${1:-}" = "--live" ]; then
  echo "  ..    live run on MTS_SCRATCH_31 (about 4 minutes)"
  curl -s -N -m 600 -X POST "$BASE/api/run" -H 'content-type: application/json' \
    -d '{"example_key":"MTSamples/scratch/MTS_SCRATCH_31"}' > "$TMP/live.sse"
  "$PY" - "$TMP/live.sse" <<'EOF' || fail=1
import json, sys
raw = open(sys.argv[1]).read()
events = [json.loads(line[6:]) for line in raw.splitlines() if line.startswith("data: ")]
done = next((e for e in events if e["type"] == "pipeline_done"), None)
if done is None:
    print(f"  FAIL  live run gave no result: {raw[:200]}"); sys.exit(1)
if done["status"] != "completed":
    print(f"  FAIL  live run {done['status']}: {str(done.get('error'))[:160]}"); sys.exit(1)
result = next(e for e in events if e["type"] == "result")
factual = result["factual"]
print(f"  OK    live run completed, accepted={done['accepted']}, "
      f"{factual['supported_claims']}/{factual['claims_assessed']} claims supported")
EOF
fi

echo
if [ "$fail" = 0 ]; then echo "Ready."; else echo "Something failed: present in Recorded mode, or fix the item above."; fi
exit "$fail"
