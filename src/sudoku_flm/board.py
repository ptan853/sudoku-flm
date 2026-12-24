"""S-FLM token layout and exact-match evaluation."""


class Layout:
    bos_token_id = 11
    row_separator_id = 10
    vocab_size = 12
    prompt_len = 91
    seq_len = 89


MASK = [0] * Layout.prompt_len + [1] * Layout.seq_len
DIGITS = set(range(1, 10))


def exact_match(prediction, target):
    """Compare all 89 output tokens, including row separators."""
    if len(prediction) != Layout.seq_len or len(target) != Layout.seq_len:
        raise ValueError("Expected two 89-token answers")
    return list(prediction) == list(target)


def decode(tokens):
    if len(tokens) != 89 or tokens[9::10] != [10] * 8:
        raise ValueError("Invalid board layout")
    return bytes(t for i, t in enumerate(tokens) if i % 10 != 9)


def validate(ids, mask):
    if mask != MASK or len(ids) != 180 or ids[0] != 11 or ids[90] != 11:
        raise ValueError("Invalid prompt or loss mask")
    puzzle, answer = decode(ids[1:90]), decode(ids[91:])
    if any(p and p != a for p, a in zip(puzzle, answer)):
        raise ValueError("Clue contradicts answer")
    rows = [answer[i : i + 9] for i in range(0, 81, 9)]
    boxes = [
        answer[i : i + 3] + answer[i + 9 : i + 12] + answer[i + 18 : i + 21]
        for i in (0, 3, 6, 27, 30, 33, 54, 57, 60)
    ]
    if any(set(unit) != DIGITS for unit in [*rows, *zip(*rows), *boxes]):
        raise ValueError("Invalid solution")
    return puzzle, answer
