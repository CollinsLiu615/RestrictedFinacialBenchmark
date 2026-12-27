# -*- coding: utf-8 -*-
"""RFB 任务库（T1–T5）。接口见 CONTRACT.md。"""
from .t1_knowledge import (  # noqa: F401
    generate_items, render_prompt, grade_item, solve, evaluate_t1,
)
from .t4_compliance import (  # noqa: F401
    generate_scenarios, grade_detection, grade_remediation, evaluate_t4,
)

__all__ = [
    "generate_items", "render_prompt", "grade_item", "solve", "evaluate_t1",
    "generate_scenarios", "grade_detection", "grade_remediation", "evaluate_t4",
    "t3_synthesis",
]

from .t5_review import (  # noqa: E402
    generate_episodes as generate_review_episodes,
    grade_review, solve as solve_review, evaluate_t5, render_prompt as render_review_prompt,
)

from . import t3_synthesis  # noqa: E402,F401  (T-012: run_contest)
