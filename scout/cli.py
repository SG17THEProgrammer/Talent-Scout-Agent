"""Command-line runner. Used to produce the two sample runs.

  python -m scout.cli --role "Data Analyst" --location "Bangalore" --out samples/clear-data-analyst-bangalore
  python -m scout.cli --role "Engineer" --location "Texas" --out samples/ambiguous-engineer-texas
"""
import argparse
import json
import sys
from pathlib import Path

from langgraph.checkpoint.memory import MemorySaver

from . import runner
from .graph import build_graph


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", required=True)
    ap.add_argument("--location", required=True)
    ap.add_argument("--details", default="")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    graph, tid = build_graph(MemorySaver()), runner.new_thread_id()
    stream = runner.start(graph, tid, args.role, args.location, args.details)
    while True:
        for node, upd in stream:
            for line in upd.get("trace", []):
                print(f"[{node}] {line}")
        paused = runner.pending_questions(graph, tid)
        if not paused:
            break
        if paused.get("kind") == "plan":
            p = paused["plan"]
            print("\nProposed search plan:")
            print(f"  titles: {p['title_variants']}\n  location: {p['location_query']!r}\n  days: {p['max_days_old']}  target: {p['target_postings']}")
            raw = input("Press Enter to approve, or type new title variants separated by commas > ").strip()
            stream = runner.resume(graph, tid, {"title_variants": [t.strip() for t in raw.split(",")]} if raw else {})
            continue
        print("\nThe agent needs more information:")
        answers = [input(f"  {i}. {q}\n     > ") for i, q in enumerate(paused["questions"], 1)]
        stream = runner.resume(graph, tid, answers)

    st = runner.final_values(graph, tid)
    print("\n" + st["markdown"])
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "brief.json").write_text(json.dumps(st["brief"], indent=2), encoding="utf-8")
        (out / "brief.md").write_text(st["markdown"], encoding="utf-8")
        (out / "questions.json").write_text(json.dumps(st["brief"]["run_notes"]["questions_asked"], indent=2), encoding="utf-8")
        print(f"\nSaved to {out}/")


if __name__ == "__main__":
    main()
