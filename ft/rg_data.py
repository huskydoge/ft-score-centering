"""Reasoning Gym chain_sum (https://github.com/open-thought/reasoning-gym) as chat data.

SFT targets are a running-sum chain of thought ("42 - 25 = 17\n17 - 73 = -56\nAnswer: -56"),
whose running total is the kind of state latent feedback can carry. RL rewards the final
"Answer:" line with the dataset's own scorer.
"""

import re

import reasoning_gym


def dataset(seed: int, size: int, terms: tuple[int, int], digits: tuple[int, int]):
    return reasoning_gym.create_dataset("chain_sum", size=size, seed=seed, min_terms=terms[0], max_terms=terms[1],
                                        min_digits=digits[0], max_digits=digits[1])


def parse_difficulty(text: str) -> tuple[tuple[int, int], tuple[int, int]]:
    """'4x2' or '2-3x1-2' -> (terms range, digits range)."""
    ranges = []
    for part in text.split("x"):
        low, _, high = part.partition("-")
        ranges.append((int(low), int(high or low)))
    return ranges[0], ranges[1]


def solution(entry: dict) -> str:
    parts = entry["metadata"]["expression"].split()
    total, lines = int(parts[0]), []
    for operator, operand in zip(parts[1::2], parts[2::2]):
        new = total + int(operand) if operator == "+" else total - int(operand)
        lines.append(f"{total} {operator} {operand} = {new}")
        total = new
    assert str(total) == entry["answer"], (entry, total)
    return "\n".join(lines + [f"Answer: {total}"])


ANSWER = re.compile(r"Answer:\s*(-?\d+)")


def reward(text: str, entry: dict, data) -> float:
    match = ANSWER.search(text)
    return float(data.score_answer(match.group(1), entry) == 1.0) if match else 0.0
