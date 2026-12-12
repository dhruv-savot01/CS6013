"""Shared settings for the concise-reasoning experiment: the grader's prompt and sampling.

Copied from ~/CS6013Fall_ProjectEval/configs/eval_config.yaml (math_instruction, sampling block) and
evaluation/common.py::build_math_prompt.
"""
GRADER_INSTRUCTION = (
    "Answer the following mathematics problem. \nPlease reason step by step, but keep the reasoning concise. \n"
    "After reasoning, output the final answer on its own last line using exactly this format: \\boxed{X}, \n"
    "where X is the final mathematical answer. Generate \\boxed{X} exactly once. \n"
    "Do not write anything after that line.\n"
)
GRADER_SAMPLING = dict(temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=1.5, repetition_penalty=1.0)
GRADER_MAX_NEW_TOKENS = 32000
MATH_CONFIGS = ("algebra", "counting_and_probability", "geometry", "intermediate_algebra",
                "number_theory", "prealgebra", "precalculus")


def grader_prompt(problem: str) -> str:
    return f"{GRADER_INSTRUCTION}\n\nProblem:\n{problem.strip()}"


# --- Answer checking, copied from ~/CS6013Fall_ProjectEval/evaluation/common.py (extract_boxed_answer,
# normalize_answer, answers_match) so non-integer answers (HMMT) are graded exactly as the course grader does.
# math_verify is imported lazily: it lives in the vLLM venv.
import re as _re


def grader_extract_boxed(text: str):
    i = text.rfind(r"\boxed")
    if i < 0:
        return None
    start = text.find("{", i)
    if start < 0:
        return None
    depth = 0
    for j in range(start, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1:j].strip()
    return None


def grader_normalize(answer: str) -> str:
    answer = answer.strip().strip("$").strip()
    answer = _re.sub(r"\\[,;:!]", "", answer)
    answer = answer.replace(r"\left", "").replace(r"\right", "")
    answer = _re.sub(r"\s+", "", answer)
    answer = answer.replace(r"\dfrac", r"\frac").replace(r"\tfrac", r"\frac")
    answer = _re.sub(r"(?<=\d),(?=\d)", "", answer)
    if len(answer) >= 2 and answer.startswith("{") and answer.endswith("}"):
        answer = answer[1:-1]
    return answer


def grader_match(prediction, gold: str) -> bool:
    from math_verify import parse, verify
    from math_verify.parser import ExprExtractionConfig, LatexExtractionConfig
    if prediction is None:
        return False
    pn, gn = grader_normalize(prediction), grader_normalize(gold)
    cfg = [LatexExtractionConfig(boxed_match_priority=0, try_extract_without_anchor=True), ExprExtractionConfig()]
    try:
        p_raw, g_raw = parse(f"\\({pn}\\)", extraction_config=cfg), parse(f"\\({gn}\\)", extraction_config=cfg)
    except Exception:
        return False
    if pn == gn:
        return True
    if not p_raw or not g_raw:
        return False
    try:
        return bool(verify(g_raw, p_raw))
    except Exception:
        return False
