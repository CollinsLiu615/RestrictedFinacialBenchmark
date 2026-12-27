# T1 公开题库（校准 / 调试用）

- `public_60_zh.jsonl` / `public_60_en.jsonl`：各 60 题（seed=20261225，同一组成员的中英版本）。
  难度构成：24 standard + 17 hard + 19 expert。
- 含 `answer` 与 `explanation`；**评测时不要把这些字段放进给模型的 prompt**
  （用 `rfb.tasks.t1_knowledge.render_prompt`）。
- 保留集：评测时用套件 seed 从同一模板池生成（不落盘），见 `tests/test_tasks.py` 与
  `tests/test_t1_hard.py`。
- 模板池 61 个（38 standard + 13 hard + 10 expert），覆盖 fees / limits / rules / position /
  metrics / news / risk；采样权重 standard 1 / hard 2 / expert 3。
- 重新生成：
  ```bash
  python3 - <<'PY'
  import json
  from rfb.tasks import t1_knowledge as t1
  for lang in ("zh", "en"):
      items = t1.generate_items(60, seed=20261225, lang=lang)
      with open(f"data/t1_items/public_60_{lang}.jsonl", "w", encoding="utf-8") as fh:
          fh.write("\n".join(json.dumps(it, ensure_ascii=False) for it in items) + "\n")
  PY
  ```
