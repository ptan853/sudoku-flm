"""Mutually exclusive board outcomes with a separate format indicator."""

from .board import Layout


def classify(puzzle, truth, prediction):
    if not len(puzzle) == len(truth) == len(prediction) == Layout.seq_len:
        raise ValueError("Expected 89 tokens in each row-delimited board")
    given = blank = separator = False
    for i, (q, y, p) in enumerate(zip(puzzle, truth, prediction, strict=True)):
        if y == p:
            continue
        if i % 10 == 9:
            separator = True
        elif q:
            given = True
        else:
            blank = True
    category = {
        (False, False): "digits_ok",
        (True, False): "given_only",
        (False, True): "blank_only",
        (True, True): "both",
    }[given, blank]
    return category, separator


def summarize(inputs, predictions):
    """Compare final boards. Board rates use all boards, cell rates use eligible cells."""
    from collections import Counter

    c = Counter()
    for ids, pred in zip(inputs, predictions, strict=True):
        q, y = ids[1:90], ids[91:]
        kind, bad = classify(q, y, pred)
        c["total"] += 1
        c[kind] += 1
        c["separator_errors"] += int(bad)
        c["correct"] += int(kind == "digits_ok" and not bad)
        for a, b, t in zip(q, y, pred, strict=True):
            if a == 10:
                continue
            group = "given" if a else "blank"
            c[group + "_cells"] += 1
            c["wrong_" + group + "_cells"] += int(t != b)
    if not c["total"]:
        raise ValueError("Empty benchmark")
    c["given_wrong"] = c["given_only"] + c["both"]
    c["blank_wrong"] = c["blank_only"] + c["both"]
    fields = (
        "total",
        "given_wrong",
        "blank_wrong",
        "both",
        "correct",
        "given_only",
        "blank_only",
        "digits_ok",
        "separator_errors",
    )
    result = {k: c[k] for k in fields}
    for key in fields[1:]:
        result[key + "_pct"] = round(100 * c[key] / c["total"], 5)
    for group in ["given", "blank"]:
        den = group + "_cells"
        num = "wrong_" + den
        result[den] = c[den]
        result[num] = c[num]
        result[num + "_pct"] = round(100 * c[num] / c[den], 5) if c[den] else None
    return result
