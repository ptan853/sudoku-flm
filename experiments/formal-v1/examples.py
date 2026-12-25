"""Deterministic Hard examples with exact coordinates and token errors."""

from audit import read, raw, names, here, json, Path

pred = {t: read(raw / n / "hard/validation/predictions.json") for t, n in names.items()}
data = Path("data/benchmark/hard/validation.jsonl").read_text().splitlines()
examples = [
    "# Hard 逐盘例子",
    "按 validation 原始顺序，在 R、K 一对一胜负中各取首例。索引从 0 开始，行列从 1 开始。句点表示原空格，星号表示非数字。比较时仍含行分隔符。",
]
for winner in ("K", "R"):
    loser = "K" if winner == "R" else "R"
    i = next(
        j
        for j in range(2000)
        if pred[winner][j]["correct"] and not pred[loser][j]["correct"]
    )
    ids = json.loads(data[i])["input_ids"]
    q, y = ids[1:90], ids[91:]
    boards = [q, y, pred["R"][i]["prediction"], pred["K"][i]["prediction"]]
    examples.extend(
        [
            f"## 第 {i} 号题，{winner} 正确，{loser} 失败",
            "\n```text\nPuzzle        Solution      R             K",
        ]
    )
    for row in range(9):
        strings = []
        for b in boards:
            strings.append(
                "".join(
                    str(d) if 1 <= d <= 9 else "." if b is q else "*"
                    for d in b[10 * row : 10 * row + 9]
                )
            )
        examples.append("     ".join(strings))
    errors = []
    for j, (actual, expected) in enumerate(
        zip(pred[loser][i]["prediction"], y, strict=True)
    ):
        if actual != expected:
            loc = (
                f"第 {j // 10 + 1} 行分隔符"
                if j % 10 == 9
                else f"R{j // 10 + 1}C{j % 10 + 1}"
            )
            errors.append(f"{loc} 预测 {actual}，应为 {expected}")
    examples.extend(
        [
            "```\n",
            f"{loser} 的错误共 {len(errors)} 处。"
            + "例如"
            + "。".join(errors[:3])
            + "。\n",
        ]
    )
(here / "examples.md").write_text(
    "\n\n".join(examples[:2]) + "\n\n" + "\n".join(examples[2:]) + "\n"
)
