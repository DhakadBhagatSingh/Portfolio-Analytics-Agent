"""Run every ground-truth question through the agent and check the answers.

A question PASSES when:
  1. the agent chose the expected tool
       type "text2sql"            -> sql_query
       type "exposure_calculator" -> exposure_calculator
  2. its result matches the expected result:
       text2sql:            the ground-truth SQL is run and compared with the result of the
                            agent's SQL (execution accuracy, not SQL text)
       exposure_calculator: the calculator is run with the ground-truth parameters and compared
                            with the agent's result (same portfolio, same numbers)

Comparison rules: column names/aliases, column order and row order are ignored; extra columns
are allowed but every expected column must be present; numbers match within 0.01 absolute or
0.01% relative (so rounding to 2 decimals is fine).

PARTIAL means: right tool and every column the agent returned matches the expected data,
but some expected columns are missing. It counts as a fail in the score, and is reported
separately because "right data, fewer columns" is a different problem from a wrong answer.

Usage:
  python evaluate.py
  python evaluate.py --dataset other.json --output reports/run.json
"""

import argparse
import json
import logging
import math
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from config import PROJECT_DIR, ConfigError, Settings, setup_logging
from database import QueryError
from llm import LLMError
from tools import ToolError, exposure_calculator, sql_query

logger = logging.getLogger("portfolio_agent.evaluate")

DEFAULT_DATASET = PROJECT_DIR / "ground_truth_dataset.json"
DEFAULT_REPORT_DIR = PROJECT_DIR / "reports"
EXPECTED_TOOL = {"text2sql": "sql_query", "exposure_calculator": "exposure_calculator"}
ABS_TOL, REL_TOL = 0.01, 1e-4
PREVIEW_ROWS = 5


class DatasetError(ValueError):
    """The ground truth file is missing, not JSON, or has the wrong structure."""


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

def load_dataset(path) -> list:
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise DatasetError(f"Dataset not found: {path}") from None
    except json.JSONDecodeError as exc:
        raise DatasetError(f"Dataset is not valid JSON: {exc}") from None

    questions = data.get("questions") if isinstance(data, dict) else None
    if not isinstance(questions, list) or not questions:
        raise DatasetError("Dataset must be an object with a non-empty 'questions' list.")
    seen = set()
    for i, q in enumerate(questions, 1):
        where = f"Question #{i}"
        if not isinstance(q, dict):
            raise DatasetError(f"{where} is not an object.")
        for key in ("id", "type", "question", "ground_truth"):
            if key not in q:
                raise DatasetError(f"{where} is missing '{key}'.")
        if q["id"] in seen:
            raise DatasetError(f"{where} repeats id {q['id']}.")
        seen.add(q["id"])
        if q["type"] not in EXPECTED_TOOL:
            raise DatasetError(f"{where} has unknown type '{q['type']}'.")
        truth = q["ground_truth"]
        if q["type"] == "text2sql" and not isinstance(truth.get("sql_query"), str):
            raise DatasetError(f"{where} (text2sql) needs ground_truth.sql_query.")
        if q["type"] == "exposure_calculator" and not isinstance(truth.get("parameters"), dict):
            raise DatasetError(f"{where} (exposure_calculator) needs ground_truth.parameters.")
    return questions


# ---------------------------------------------------------------------------
# Result comparison
# ---------------------------------------------------------------------------

def _as_number(value):
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.replace(",", ""))
        except ValueError:
            return None
    return None


def values_match(expected, actual) -> bool:
    if expected is None or actual is None:
        return expected is None and actual is None
    a, b = _as_number(expected), _as_number(actual)
    if a is not None and b is not None and (isinstance(expected, (int, float)) or isinstance(actual, (int, float))):
        return math.isclose(a, b, rel_tol=REL_TOL, abs_tol=ABS_TOL)
    return str(expected).strip().lower() == str(actual).strip().lower()


def _rows_match(expected_rows, actual_rows) -> bool:
    """Same multiset of rows (order ignored), comparing values with values_match."""
    if len(expected_rows) != len(actual_rows):
        return False
    unused = list(actual_rows)
    for exp in expected_rows:
        for i, act in enumerate(unused):
            if all(values_match(e, a) for e, a in zip(exp, act)):
                del unused[i]
                break
        else:
            return False
    return True


def _find_mapping(base: dict, other: dict):
    """Map every column of `base` to a distinct column of `other` so that whole rows match.
    Returns the list of `other` column indexes, or None."""
    base_rows, other_rows = base["rows"], other["rows"]
    n_base, n_other = len(base["columns"]), len(other["columns"])
    if n_other < n_base:
        return None
    candidates = []
    for j in range(n_base):
        col = [[row[j]] for row in base_rows]
        matches = [c for c in range(n_other) if _rows_match(col, [[row[c]] for row in other_rows])]
        if not matches:
            return None
        candidates.append(matches)

    def assign(j, chosen):
        if j == n_base:
            projected = [[row[c] for c in chosen] for row in other_rows]
            return chosen if _rows_match(base_rows, projected) else None
        for c in candidates[j]:
            if c not in chosen:
                found = assign(j + 1, chosen + [c])
                if found:
                    return found
        return None

    return assign(0, [])


def compare_results(expected: dict, actual: dict) -> tuple:
    """Return (status, reason) with status "pass", "partial" or "fail"."""
    actual = {"columns": actual.get("columns") or [], "rows": actual.get("rows") or []}
    if len(expected["rows"]) != len(actual["rows"]):
        return "fail", f"expected {len(expected['rows'])} rows, got {len(actual['rows'])}"
    if not expected["rows"]:
        return "pass", "both results are empty"
    if _find_mapping(expected, actual) is not None:
        return "pass", "results match"

    # Every agent column found in the expected result, but not the other way round?
    reverse = _find_mapping(actual, expected) if actual["columns"] else None
    if reverse is not None:
        missing = [name for i, name in enumerate(expected["columns"]) if i not in reverse]
        return "partial", f"values match, but expected columns are missing: {', '.join(missing)}"

    for j, name in enumerate(expected["columns"]):
        col = [[row[j]] for row in expected["rows"]]
        if not any(_rows_match(col, [[row[c]] for row in actual["rows"]]) for c in range(len(actual["columns"]))):
            return "fail", f"no column in the agent's result matches expected column '{name}'"
    return "fail", "column values match individually but not row by row"


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def expected_result(conn, question: dict) -> dict:
    truth = question["ground_truth"]
    if question["type"] == "text2sql":
        return sql_query(conn, truth["sql_query"])
    return exposure_calculator(conn, **truth["parameters"])


def evaluate_question(agent, question: dict) -> dict:
    record = {"id": question["id"], "type": question["type"],
              "difficulty": question.get("difficulty", "unknown"), "question": question["question"],
              "expected_tool": EXPECTED_TOOL[question["type"]]}
    try:
        expected = expected_result(agent.conn, question)
    except (QueryError, ToolError, TypeError) as exc:
        return {**record, "status": "fail", "reason": f"ground truth could not be computed: {exc}"}

    response = agent.answer_question(question["question"], use_cache=False)
    record.update(agent_tool=response.tool, agent_model=response.model, agent_arguments=response.arguments,
                  agent_error=response.error, agent_message=response.message,
                  seconds=round(response.elapsed_seconds, 2), expected=expected, actual=response.result)

    if response.tool != record["expected_tool"]:
        why = f" ({response.error or response.message})" if (response.error or response.message) else ""
        return {**record, "status": "fail",
                "reason": f"wrong tool: expected {record['expected_tool']}, got {response.tool}{why}"}
    if response.error:
        return {**record, "status": "fail", "reason": f"agent error: {response.error}"}
    if question["type"] == "exposure_calculator" and response.result["portfolio_id"] != expected["portfolio_id"]:
        return {**record, "status": "fail", "reason": f"wrong portfolio: expected {expected['portfolio_name']}, "
                                                      f"got {response.result['portfolio_name']}"}
    status, reason = compare_results(expected, response.result)
    return {**record, "status": status, "reason": reason}


def run_evaluation(agent, questions: list, on_result=None) -> list:
    """Evaluate every question; one failure never stops the run. on_result(i, record) is optional."""
    records = []
    for i, question in enumerate(questions, 1):
        try:
            record = evaluate_question(agent, question)
        except Exception as exc:
            logger.exception("Evaluation of question %s crashed", question.get("id"))
            record = {"id": question.get("id"), "type": question.get("type"),
                      "difficulty": question.get("difficulty", "unknown"), "question": question.get("question"),
                      "expected_tool": EXPECTED_TOOL.get(question.get("type")),
                      "status": "fail", "reason": f"unexpected error: {type(exc).__name__}: {exc}"}
        logger.info("Q%s %s: %s", record["id"], record["status"].upper(), record["reason"])
        records.append(record)
        if on_result:
            on_result(i, record)
    return records


def summarize(records: list) -> dict:
    def group(rs):
        passed = sum(r["status"] == "pass" for r in rs)
        return {"passed": passed, "partial": sum(r["status"] == "partial" for r in rs),
                "total": len(rs), "accuracy": round(passed / len(rs), 3) if rs else 0.0}

    summary = {"overall": group(records)}
    for key in ("type", "difficulty"):
        buckets = defaultdict(list)
        for r in records:
            buckets[r[key]].append(r)
        summary[f"by_{key}"] = {name: group(rs) for name, rs in buckets.items()}
    return summary


# ---------------------------------------------------------------------------
# Console output
# ---------------------------------------------------------------------------

def _preview(result) -> str:
    if not result:
        return "    (none)"
    rows = result.get("rows") or []
    lines = [f"    columns: {result.get('columns')}"] + [f"    {row}" for row in rows[:PREVIEW_ROWS]]
    if len(rows) > PREVIEW_ROWS:
        lines.append(f"    ... {len(rows) - PREVIEW_ROWS} more rows")
    return "\n".join(lines)


def print_record(r: dict) -> None:
    print(f"[{r['status'].upper()}] Q{r['id']} ({r['type']}, {r['difficulty']}): {r['question']}")
    print(f"  tool: expected {r['expected_tool']}, got {r.get('agent_tool')} (model: {r.get('agent_model')})")
    args = r.get("agent_arguments") or {}
    if "sql" in args:
        print(f"  agent SQL: {args['sql']}")
        if args.get("params"):
            print(f"  params:    {args['params']}")
    elif args:
        print(f"  agent arguments: {args}")
    print(f"  result: {r['reason']}")
    if r["status"] != "pass" and "expected" in r:
        print("  expected:\n" + _preview(r["expected"]))
        print("  got:\n" + _preview(r.get("actual")))
    print()


def print_summary(summary: dict) -> None:
    def line(label, g):
        partial = f", {g['partial']} partial" if g["partial"] else ""
        return f"  {label:<28} {g['passed']}/{g['total']} ({g['accuracy']:.0%}){partial}"

    print("=" * 60)
    print("SUMMARY")
    print(line("overall", summary["overall"]))
    for key in ("by_type", "by_difficulty"):
        for name, g in summary[key].items():
            print(line(f"{key[3:]}={name}", g))


def write_report(path: Path, models: list, records: list, summary: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    report = {"created": datetime.now().isoformat(timespec="seconds"), "models": models,
              "summary": summary, "questions": records}
    path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate the portfolio agent against the ground truth dataset.")
    parser.add_argument("--dataset", default=DEFAULT_DATASET, help="Path to the ground truth JSON file.")
    parser.add_argument("--output", help="Where to save the JSON report (default: reports/evaluation_<time>.json).")
    parser.add_argument("-v", "--verbose", action="store_true", help="Also print the log to the console.")
    args = parser.parse_args()

    from agent import PortfolioAgent  # imported here so the comparison functions load without the agent

    try:
        settings = Settings.from_env()
        setup_logging(settings, verbose=args.verbose)
        questions = load_dataset(args.dataset)
        agent = PortfolioAgent(settings)
    except (ConfigError, DatasetError, FileNotFoundError, ValueError, LLMError) as exc:
        print(f"Could not start the evaluation: {exc}", file=sys.stderr)
        return 1

    print(f"Evaluating {len(questions)} questions. Models: {', '.join(agent.models)} "
          "(first = main, rest = fallbacks)\n")
    started = time.perf_counter()
    records = run_evaluation(agent, questions, on_result=lambda _i, r: print_record(r))
    summary = summarize(records)
    print_summary(summary)

    output = Path(args.output) if args.output else (
        DEFAULT_REPORT_DIR / f"evaluation_{datetime.now():%Y%m%d_%H%M%S}.json")
    try:
        print(f"\nReport saved to {write_report(output, agent.models, records, summary)} "
              f"({time.perf_counter() - started:.0f}s)")
    except OSError as exc:
        print(f"\nCould not save the report: {exc}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
