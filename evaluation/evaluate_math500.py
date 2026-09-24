#!/usr/bin/env python3
"""Evaluate an instruction-tuned Hugging Face model on MATH-500.

MATH-500 is the 500-problem subset of Hendrycks et al. MATH used by OpenAI's
"Let's Verify Step by Step" (arXiv:2305.20050). It is used here as the *hard*
counterpart to MMLU-Pro math: the latter is 10-way multiple choice and is close
to saturated for this model (~0.87), which leaves little headroom for
quantization damage to show up. MATH-500 is free-form, so a model cannot
recover a lost derivation by guessing among choices, and it ships a `level`
field (1-5) that lets accuracy be broken down by difficulty.

Grading free-form answers
-------------------------
Unlike the MCQ evaluators in this directory, a prediction here is a LaTeX
expression, so string equality is far too strict: ``\\left( 3, \\frac{\\pi}{2}
\\right)`` and ``(3,\\frac{\\pi}{2})`` are the same answer. Equivalence is
therefore checked in four escalating stages (see ``answers_equivalent``), from
cheap string normalization up to a symbolic check. The escalation matters for
*fairness between arms*: a grader that is too strict manufactures accuracy
differences out of formatting noise, which is exactly the kind of artifact this
comparison must not have.

Usage
-----
    python evaluation/evaluate_math500.py --model <path> --output out.json
    python evaluation/evaluate_math500.py --model <path> --levels 4 5
"""

from __future__ import annotations

import argparse
import csv
import random
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from datasets import load_dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (
    DEFAULT_MODEL,
    EvalExample,
    EvalPrediction,
    configure_logging,
    generate_responses,
    load_model_and_tokenizer,
    save_results,
    summarize_predictions,
)

DATASET_ID = "HuggingFaceH4/MATH-500"

MATH_INSTRUCTION = (
    "Solve the following mathematics problem. Reason carefully, but keep the "
    "reasoning concise. After reasoning, output the final answer on its own last "
    "line using exactly this format: \\boxed{ANSWER} where ANSWER is the final "
    "simplified expression or value. Do not write anything after that line."
)


def build_math_prompt(problem: str) -> str:
    return f"{MATH_INSTRUCTION}\n\nProblem:\n{problem.strip()}\n"


# ---------------------------------------------------------------------------
# Answer extraction
# ---------------------------------------------------------------------------

_BOXED_START = re.compile(r"\\(?:boxed|fbox)\s*")


def extract_boxed(text: str) -> str | None:
    """Return the content of the LAST ``\\boxed{...}`` in ``text``.

    A regex cannot do this: answers nest braces (``\\boxed{\\frac{1}{2}}``), so
    the closing brace must be found by counting depth, skipping escaped braces
    such as ``\\{``. Falls back to the ``\\boxed 5`` (no-brace) form, which the
    model occasionally emits.
    """
    best: str | None = None
    for match in _BOXED_START.finditer(text):
        i = match.end()
        if i < len(text) and text[i] == "{":
            depth = 0
            j = i
            while j < len(text):
                ch = text[j]
                if ch == "\\":
                    j += 2
                    continue
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        best = text[i + 1 : j]
                        break
                j += 1
        else:
            tail = re.match(r"([^\s$]+)", text[i:])
            if tail:
                best = tail.group(1)
    return best.strip() if best is not None else None


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------

# Unit / prose nouns that appear in gold answers but carry no mathematical
# content ("24 square units" == "24"). Taken from the Minerva normalization
# (Lewkowycz et al., arXiv:2206.14858, App. F) and the MATH release's own
# grading script.
_REMOVED = [
    "square", "ways", "integers", "dollars", "mph", "inches", "hours", "km",
    "units", "\\ldots", "sue", "points", "feet", "minutes", "digits", "cents",
    "degrees", "cm", "gm", "pounds", "meters", "meals", "edges", "students",
    "childrentickets", "multiples", "\\text{s}", "\\text{.}", "\\text{\ns}",
    "\\text{}^2", "\\text{}^3", "\\text{\n}", "\\text{}", "\\mathrm{th}",
    "^\\circ", "^{\\circ}", "\\;", ",\\!", "{,}", '"', "\\dots", "\\!",
]

_SUBS = [
    ("\\left", ""), ("\\right", ""),
    ("\\dfrac", "\\frac"), ("\\tfrac", "\\frac"),
    ("\\cdot", "*"), ("^{\\circ}", ""), ("^\\circ", ""),
    ("\\$", ""), ("$", ""), ("\\%", ""), ("%", ""),
    ("\\(", ""), ("\\)", ""),
    ("\\text{and}", ","), ("\\mbox", "\\text"),
    ("\\ ", " "),
    ("\u00b0", ""),
]


def normalize_answer(answer: str) -> str:
    """Canonicalize a LaTeX answer so cosmetic differences compare equal."""
    s = answer.strip()

    # Strip a wrapping \text{...} that holds the whole answer.
    m = re.fullmatch(r"\\text\s*\{(.*)\}", s, flags=re.DOTALL)
    if m:
        s = m.group(1)

    for a, b in _SUBS:
        s = s.replace(a, b)

    # Whitespace goes BEFORE the token removal, not after: gold answers write
    # "24\\text{ square units}", and only once the spaces are gone do "square"
    # and "units" leave behind a bare "\\text{}" that the removal list can
    # match. (This is why the reference Minerva list contains run-together
    # entries like "childrentickets".)
    s = s.replace(" ", "")
    for token in _REMOVED:
        s = s.replace(token, "")

    # "x = 5" / "\theta = \pi" -> keep only the right-hand side, but only when
    # the left side is a bare symbol, so equations like "y=2x+1" survive.
    m = re.fullmatch(r"[A-Za-z]\w*|\\[A-Za-z]+", s.split("=")[0].strip())
    if m and s.count("=") == 1:
        s = s.split("=", 1)[1]

    # \frac12 -> \frac{1}{2}; \sqrt3 -> \sqrt{3}
    s = re.sub(r"\\frac(\d)(\d)", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\frac\{([^{}]+)\}(\d)", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\sqrt(\w)", r"\\sqrt{\1}", s)

    # 1,000 -> 1000 (thousands separators only, not tuple commas)
    s = re.sub(r"(\d),(?=\d{3}(\D|$))", r"\1", s)

    s = s.rstrip(".")
    # .5 -> 0.5 and trailing "5." -> "5"
    s = re.sub(r"(?<![\d)])\.(\d)", r"0.\1", s)
    # Token removal can empty out a \text{...} wrapper; drop the husk.
    s = s.replace("\\text{}", "")
    return s


def _to_number(s: str) -> float | None:
    """Best-effort numeric value of a normalized answer, else None."""
    try:
        return float(s)
    except ValueError:
        pass
    m = re.fullmatch(r"\\frac\{(-?[\d.]+)\}\{(-?[\d.]+)\}", s)
    if m:
        try:
            denom = float(m.group(2))
            return float(m.group(1)) / denom if denom else None
        except (ValueError, ZeroDivisionError):
            return None
    m = re.fullmatch(r"(-?[\d.]+)/(-?[\d.]+)", s)
    if m:
        try:
            denom = float(m.group(2))
            return float(m.group(1)) / denom if denom else None
        except (ValueError, ZeroDivisionError):
            return None
    return None


def _split_tuple(s: str) -> list[str] | None:
    """Split ``(a,b)`` / ``[a,b]`` into parts, respecting nesting."""
    if len(s) < 2 or s[0] not in "([" or s[-1] not in ")]":
        return None
    inner, depth, parts, cur = s[1:-1], 0, [], []
    for ch in inner:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    parts.append("".join(cur))
    return parts if len(parts) > 1 else None


_SYMPY_MAX_LEN = 80
_SYMPY_TIMEOUT_S = 5


def _sympy_equiv(a: str, b: str) -> bool:
    """Symbolic equality via sympy, if the LaTeX parser is available.

    Bounded on purpose. This stage costs ~1s on an expression sympy cannot
    parse and can run away entirely on a pathological one, while the other
    three stages are microseconds. Since it only ever runs on the minority of
    answers that survive normalization, a length cap plus a wall-clock alarm
    keeps a 500-problem eval from being dominated by the grader.
    """
    if len(a) > _SYMPY_MAX_LEN or len(b) > _SYMPY_MAX_LEN:
        return False
    try:
        import sympy
        from sympy.parsing.latex import parse_latex
    except Exception:
        return False

    import signal

    def _timeout(_sig, _frame):
        raise TimeoutError

    try:
        prev = signal.signal(signal.SIGALRM, _timeout)
        signal.setitimer(signal.ITIMER_REAL, _SYMPY_TIMEOUT_S)
    except (ValueError, AttributeError):
        prev = None  # not the main thread, or no SIGALRM: run unguarded

    try:
        ea, eb = parse_latex(a), parse_latex(b)
        diff = sympy.simplify(ea - eb)
        return bool(diff == 0)
    except Exception:
        # Unparseable LaTeX is common and expected; treat as "not proven equal".
        return False
    finally:
        if prev is not None:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, prev)


def answers_equivalent(pred: str | None, gold: str) -> bool:
    """Four escalating stages, cheapest first."""
    if pred is None:
        return False

    np_, ng = normalize_answer(pred), normalize_answer(gold)
    if np_ == ng:
        return True
    if not np_:
        return False

    # 2. numeric
    va, vb = _to_number(np_), _to_number(ng)
    if va is not None and vb is not None:
        return abs(va - vb) <= 1e-6 * max(1.0, abs(vb))

    # 3. tuples / coordinate pairs, elementwise
    ta, tb = _split_tuple(np_), _split_tuple(ng)
    if ta is not None and tb is not None and len(ta) == len(tb):
        return all(answers_equivalent(x, y) for x, y in zip(ta, tb))

    # 4. symbolic
    return _sympy_equiv(np_, ng)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


def build_math500_examples(
    limit: int | None = None,
    levels: list[str] | None = None,
    subjects: list[str] | None = None,
    sample: int | None = None,
    sample_seed: int = 0,
) -> list[EvalExample]:
    """Build the evaluation set.

    ``limit`` truncates to the first N examples. That is a *contiguous* slice,
    and MATH-500 is ordered by subject and level, so a limited run is skewed
    toward whatever subjects sort first -- fine for a smoke test, wrong for a
    measurement.

    ``sample`` instead draws N examples *stratified by difficulty level*: each
    level contributes in proportion to its share of the full set (largest
    remainder, so the quotas sum exactly to N). Per-level accuracy is the main
    diagnostic for a compressed model -- it is what distinguishes "ran out of
    precision on hard problems" from "generation is broken" -- so the level
    breakdown must not carry sampling noise of its own, and every level must be
    populated enough to read.

    The picked indices are emitted grouped by level. Shards stride this list,
    so each shard receives an even share of every level rather than a random
    draw of the mix. The draw is deterministic given ``sample_seed``, so
    separate arms (and a control subset later by ``example_id``) see exactly
    the same problems.
    """
    dataset = load_dataset(DATASET_ID, split="test")

    if levels:
        allowed = {str(x) for x in levels}
        dataset = dataset.filter(lambda x: str(x["level"]) in allowed)
    if subjects:
        allowed_s = {s.lower() for s in subjects}
        dataset = dataset.filter(lambda x: str(x["subject"]).lower() in allowed_s)
    if limit is not None:
        dataset = dataset.select(range(min(limit, len(dataset))))
    if sample is not None and sample < len(dataset):
        by_level: dict[str, list[int]] = defaultdict(list)
        for i, lvl in enumerate(dataset["level"]):
            by_level[str(lvl)].append(i)

        # Proportional quotas, largest-remainder so they sum to exactly `sample`
        # and no level is rounded out of existence.
        total = len(dataset)
        exact = {k: sample * len(v) / total for k, v in by_level.items()}
        quota = {k: int(v) for k, v in exact.items()}
        for k in sorted(by_level, key=lambda k: exact[k] - quota[k], reverse=True):
            if sum(quota.values()) >= sample:
                break
            quota[k] += 1

        rng = random.Random(sample_seed)
        picked: list[int] = []
        for lvl in sorted(by_level):
            idxs = by_level[lvl]
            picked.extend(sorted(rng.sample(idxs, min(quota[lvl], len(idxs)))))
        dataset = dataset.select(picked)

    return [
        EvalExample(
            example_id=str(doc["unique_id"]),
            prompt=build_math_prompt(doc["problem"]),
            gold=str(doc["answer"]),
            metadata={"level": str(doc["level"]), "subject": doc.get("subject")},
        )
        for doc in dataset
    ]


CHECKPOINT_FIELDS = ["example_id", "gold", "prediction", "correct", "level", "subject", "response"]


def _load_checkpoint(checkpoint_csv: Path) -> dict[str, EvalPrediction]:
    """Load already-graded examples from a prior (possibly killed) run."""
    done: dict[str, EvalPrediction] = {}
    if not checkpoint_csv.exists():
        return done
    with open(checkpoint_csv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            done[row["example_id"]] = EvalPrediction(
                example_id=row["example_id"],
                gold=row["gold"],
                prediction=row["prediction"] or None,
                correct=row["correct"] == "True",
                response=row["response"],
                metadata={"level": row["level"], "subject": row["subject"]},
            )
    return done


def run_math_eval(
    examples,
    model,
    tokenizer,
    *,
    max_new_tokens,
    temperature,
    batch_size,
    checkpoint_csv: str | Path | None = None,
) -> list[EvalPrediction]:
    """Run generation + grading, checkpointing every batch to a CSV.

    ``evaluate.py`` writes its aggregate result JSON only after every example
    finishes -- a job killed mid-run (Slurm time limit, OOM, preemption) loses
    all of it. Writing one CSV row per graded example, flushed immediately,
    means the examples already done survive that kill, and re-running with the
    same ``checkpoint_csv`` resumes instead of starting over.
    """
    checkpoint_path = Path(checkpoint_csv) if checkpoint_csv else None
    done = _load_checkpoint(checkpoint_path) if checkpoint_path else {}
    remaining = [ex for ex in examples if ex.example_id not in done]
    if done:
        print(f"[checkpoint] resuming from {checkpoint_path}: {len(done)} already done, {len(remaining)} remaining")

    predictions: list[EvalPrediction] = list(done.values())

    csv_file = None
    csv_writer = None
    if checkpoint_path is not None and remaining:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        is_new = not checkpoint_path.exists()
        csv_file = open(checkpoint_path, "a", newline="", encoding="utf-8")
        csv_writer = csv.DictWriter(csv_file, fieldnames=CHECKPOINT_FIELDS)
        if is_new:
            csv_writer.writeheader()
            csv_file.flush()

    def on_batch(start: int, batch_responses: list[str]) -> None:
        batch_examples = remaining[start : start + len(batch_responses)]
        for ex, response in zip(batch_examples, batch_responses):
            pred = extract_boxed(response)
            prediction = EvalPrediction(
                example_id=ex.example_id,
                gold=ex.gold,
                prediction=pred,
                correct=answers_equivalent(pred, ex.gold),
                response=response,
                metadata=ex.metadata,
            )
            predictions.append(prediction)
            if csv_writer is not None:
                csv_writer.writerow(
                    {
                        "example_id": prediction.example_id,
                        "gold": prediction.gold,
                        "prediction": prediction.prediction or "",
                        "correct": prediction.correct,
                        "level": ex.metadata.get("level", ""),
                        "subject": ex.metadata.get("subject", ""),
                        "response": prediction.response,
                    }
                )
                csv_file.flush()

    try:
        if remaining:
            generate_responses(
                model,
                tokenizer,
                [ex.prompt for ex in remaining],
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                batch_size=batch_size,
                desc="MATH-500",
                on_batch=on_batch,
            )
    finally:
        if csv_file is not None:
            csv_file.close()

    return predictions


def grouped_accuracy(predictions, key: str) -> dict[str, dict[str, Any]]:
    buckets: dict[str, list[bool]] = defaultdict(list)
    for pred in predictions:
        buckets[str(pred.metadata.get(key, "unknown"))].append(pred.correct)
    return {
        k: {
            "num_examples": len(v),
            "num_correct": sum(1 for x in v if x),
            "accuracy": sum(1 for x in v if x) / len(v) if v else 0.0,
        }
        for k, v in sorted(buckets.items())
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=DEFAULT_MODEL, help="HF model id or local path")
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    p.add_argument("--device-map", default="auto")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--max-new-tokens", type=int, default=4096)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--limit", type=int, default=None,
                   help="take the FIRST N examples (contiguous; skewed by subject order)")
    p.add_argument("--sample", type=int, default=None,
                   help="draw N examples uniformly at random (deterministic under --sample-seed)")
    p.add_argument("--sample-seed", type=int, default=0,
                   help="seed for --sample; arms must share it to see the same problems")
    p.add_argument("--shard", type=int, default=0,
                   help="which shard of the dataset this job evaluates (0-indexed)")
    p.add_argument("--num-shards", type=int, default=1,
                   help="split the examples into N disjoint shards so they can run in parallel")
    p.add_argument("--levels", nargs="*", default=None, help="Difficulty levels, e.g. --levels 4 5")
    p.add_argument("--subjects", nargs="*", default=None)
    p.add_argument("--output", default=None)
    p.add_argument(
        "--checkpoint-csv",
        default=None,
        help="Per-example results are appended here as they're graded, so a "
        "killed run (Slurm time limit, OOM, ...) doesn't lose progress -- "
        "re-running with the same path resumes. Defaults to "
        "'<output>.checkpoint.csv' when --output is given.",
    )
    p.add_argument("--verbose", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    configure_logging(args.verbose)

    examples = build_math500_examples(
        args.limit, args.levels, args.subjects,
        sample=args.sample, sample_seed=args.sample_seed,
    )
    if args.num_shards > 1:
        # Stride, not block: consecutive MATH-500 examples are correlated by
        # subject/level, so a contiguous slice would give each shard a skewed
        # difficulty mix and make per-shard numbers non-comparable. Striding
        # keeps every shard distributionally close to the whole set.
        total = len(examples)
        examples = examples[args.shard::args.num_shards]
        print(f"shard {args.shard}/{args.num_shards}: {len(examples)} of {total} examples")
    print(f"Loaded {len(examples)} MATH-500 examples")

    checkpoint_csv = args.checkpoint_csv
    if checkpoint_csv is None and args.output:
        checkpoint_csv = str(Path(args.output).with_suffix(".checkpoint.csv"))

    model, tokenizer = load_model_and_tokenizer(
        args.model, dtype=args.dtype, device_map=args.device_map
    )
    predictions = run_math_eval(
        examples,
        model,
        tokenizer,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        batch_size=args.batch_size,
        checkpoint_csv=checkpoint_csv,
    )

    summary = summarize_predictions(predictions)
    by_level = grouped_accuracy(predictions, "level")
    by_subject = grouped_accuracy(predictions, "subject")

    print(
        f"MATH-500 accuracy: {summary['accuracy']:.4f} "
        f"({summary['num_correct']}/{summary['num_examples']}), "
        f"parse_rate={summary['parse_rate']:.4f}"
    )
    for level, stats in by_level.items():
        print(f"  level {level}: {stats['accuracy']:.4f} "
              f"({stats['num_correct']}/{stats['num_examples']})")

    if args.output:
        save_results(
            args.output,
            benchmark="math500",
            model_name=args.model,
            summary={**summary, "by_level": by_level, "by_subject": by_subject},
            predictions=predictions,
            extra={
                "limit": args.limit,
                "sample": args.sample,
                "sample_seed": args.sample_seed,
                "levels": args.levels,
                "subjects": args.subjects,
                "temperature": args.temperature,
                "max_new_tokens": args.max_new_tokens,
                "batch_size": args.batch_size,
            },
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
