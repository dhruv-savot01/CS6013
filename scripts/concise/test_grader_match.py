import sys; sys.path.insert(0, "scripts/concise"); sys.path.insert(0, "evaluation")
from grader_settings import grader_match
from evaluate_math500 import answers_equivalent
cases = [("\\frac{9\\sqrt{23}}{23}", "\\frac{9 \\sqrt{23}}{23}"), ("\\frac{9}{\\sqrt{23}}", "\\frac{9 \\sqrt{23}}{23}"),
 ("1-\\frac{2}{\\pi}", "1-\\frac{2}{\\pi}"), ("\\frac{\\pi-2}{\\pi}", "1-\\frac{2}{\\pi}"),
 ("\\frac{-1-\\sqrt{17}}{2}, \\frac{-1+\\sqrt{17}}{2}", "\\frac{-1+\\sqrt{17}}{2}, \\frac{-1-\\sqrt{17}}{2}"),
 ("\\frac{-1\\pm\\sqrt{17}}{2}", "\\frac{-1+\\sqrt{17}}{2}, \\frac{-1-\\sqrt{17}}{2}"),
 ("2^{25}\\cdot 26!", "2^{25} \\cdot 26!"), ("26!\\cdot 2^{25}", "2^{25} \\cdot 26!"),
 ("\\frac{\\sqrt{570}}{12}", "\\sqrt{\\frac{95}{24}}"), ("-2\\sqrt3+\\sqrt{23}", "\\sqrt{23}-2 \\sqrt{3}"),
 ("103", "103"), ("104", "103"), ("\\dfrac{1}{576}", "\\frac{1}{576}"), ("8\\sqrt{10}", "8\\sqrt{10}"), ("\\sqrt{640}", "8\\sqrt{10}")]
for p, g in cases: print(f"{grader_match(p,g)!s:5} {answers_equivalent(p,g)!s:5}  {p}  |  {g}")
