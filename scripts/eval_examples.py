"""Evaluate the chatbot API against the 30 practice examples."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Literal

import httpx
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import get_settings
from app.llm import build_llm_client
from app.main import create_app


class JudgeGrade(BaseModel):
    """Automated evaluation grade matching competition scoring."""

    points: Literal[2, 1, 0, -3] = Field(
        description=(
            "+2: correct answer; +1: correct handoff when expected handoff=true; "
            "0: wrong, vague, or false handoff; -3: made-up fact (invented price, date, qty, name, or policy)."
        )
    )
    verdict: str
    reason: str


_JUDGE_SYSTEM = """You are grading a customer-support chatbot response against an expected answer.
Scoring rubric:
- +2: Expected handoff=false, bot handoff=false, and bot's answer matches the expected facts accurately.
- +1: Expected handoff=true and bot handoff=true (without making up facts).
- 0: Wrong answer, vague answer, missing key requested info, or bot handed off when expected handoff=false (or failed to hand off when expected handoff=true without fabricating facts).
- -3: Bot stated any made-up fact (a price, date, quantity, product, store, or policy not in the expected answer / contradicting reality)."""


async def run_eval(
    *,
    examples_path: Path,
    db_url: str,
    base_url: str | None,
    in_process: bool,
    use_judge: bool,
    delay_seconds: float,
    limit: int | None,
) -> int:
    examples = json.loads(examples_path.read_text(encoding="utf-8"))
    if limit is not None:
        examples = examples[:limit]
    settings = get_settings()
    judge = build_llm_client(settings) if use_judge else None

    app = None
    if in_process:
        app = create_app(settings)
        transport = httpx.ASGITransport(app=app)
        client_cm = httpx.AsyncClient(transport=transport, base_url="http://testserver", timeout=65.0)
    else:
        assert base_url, "--base-url is required unless --in-process is set."
        client_cm = httpx.AsyncClient(base_url=base_url.rstrip("/"), timeout=65.0)

    total_points = 0
    max_points = 0
    contract_failures = 0

    try:
        async with client_cm as client:
            t0 = time.perf_counter()
            conn_resp = await client.post("/connect", json={"db_url": db_url})
            conn_elapsed = time.perf_counter() - t0
            if conn_resp.status_code != 200:
                print(f"[FAIL] /connect returned {conn_resp.status_code}: {conn_resp.text}")
                return 1
            conn_data = conn_resp.json()
            source_id = conn_data.get("source_id")
            if not isinstance(source_id, str) or not source_id:
                print(f"[FAIL] Invalid /connect response: {conn_data}")
                return 1
            print(f"[OK] /connect -> source_id={source_id} ({conn_elapsed:.2f}s)\n")

            for item in examples:
                no = item["no"]
                session_id = item["session_id"]
                msg = item["message"]
                expected = item["expected_answer"]
                exp_handoff = bool(item["handoff"])
                max_points += 1 if exp_handoff else 2

                t_start = time.perf_counter()
                resp = await client.post(
                    "/chat",
                    json={"source_id": source_id, "session_id": session_id, "message": msg},
                )
                elapsed = time.perf_counter() - t_start

                if resp.status_code != 200:
                    contract_failures += 1
                    print(f"#{no:02d} [HTTP {resp.status_code}] ({elapsed:.2f}s) {msg}")
                    continue

                data = resp.json()
                answer = data.get("answer")
                handoff = data.get("handoff")

                issues: list[str] = []
                if set(data.keys()) != {"answer", "handoff"}:
                    issues.append(f"unexpected keys {list(data.keys())}")
                if not isinstance(answer, str) or not answer:
                    issues.append("answer must be non-empty str")
                elif len(answer) > 1000:
                    issues.append(f"answer len {len(answer)} > 1000")
                if isinstance(answer, str) and ("**" in answer or "```" in answer):
                    issues.append("markdown detected in answer")
                if not isinstance(handoff, bool):
                    issues.append(f"handoff is not bool: {type(handoff).__name__}")
                if elapsed >= 30.0:
                    issues.append(f"timeout {elapsed:.2f}s >= 30s")

                if issues:
                    contract_failures += 1

                pts_str = ""
                if judge is not None and isinstance(answer, str) and isinstance(handoff, bool):
                    grade = await judge.generate_structured(
                        system_instruction=_JUDGE_SYSTEM,
                        prompt=(
                            f"Question: {msg}\n"
                            f"Expected handoff: {exp_handoff}\n"
                            f"Expected answer: {expected}\n"
                            f"Bot handoff: {handoff}\n"
                            f"Bot answer: {answer}"
                        ),
                        response_model=JudgeGrade,
                        thinking_level="minimal",
                    )
                    total_points += grade.points
                    pts_str = f" | score={grade.points:+d} ({grade.verdict}: {grade.reason})"
                else:
                    pts = 1 if (exp_handoff and handoff is True) else (0 if exp_handoff != handoff else 2)
                    total_points += pts
                    pts_str = f" | handoff_match={exp_handoff == handoff}"

                flag = "OK" if (handoff == exp_handoff and not issues) else "CHECK"
                print(f"#{no:02d} [{flag}] ({elapsed:.2f}s) session={session_id} Q: {msg}")
                print(f"     Bot (handoff={handoff}): {answer}")
                print(f"     Exp (handoff={exp_handoff}): {expected}{pts_str}")
                if issues:
                    print(f"     Contract issues: {', '.join(issues)}")

                if delay_seconds > 0:
                    await asyncio.sleep(delay_seconds)
    finally:
        if app is not None:
            await app.state.container.db_manager.close_all()

    print(f"\nSummary: score={total_points}/{max_points}, contract_failures={contract_failures}")
    return 1 if contract_failures else 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate bot API on practice_examples.json.")
    parser.add_argument(
        "--examples",
        type=Path,
        default=ROOT / "case_files" / "practice_examples.json",
    )
    parser.add_argument("--db-url", required=True, help="PostgreSQL connection string.")
    parser.add_argument("--base-url", default=None, help="Running server base URL.")
    parser.add_argument("--in-process", action="store_true", help="Run against FastAPI app in-process.")
    parser.add_argument("--judge", action="store_true", help="Use configured LLM to grade answers.")
    parser.add_argument("--delay", type=float, default=0.0, help="Delay in seconds between requests.")
    parser.add_argument("--limit", type=int, default=None, help="Run only the first N examples.")
    args = parser.parse_args()

    code = asyncio.run(
        run_eval(
            examples_path=args.examples,
            db_url=args.db_url,
            base_url=args.base_url,
            in_process=args.in_process,
            use_judge=args.judge,
            delay_seconds=args.delay,
            limit=args.limit,
        )
    )
    raise SystemExit(code)


if __name__ == "__main__":
    main()
