from collections import Counter
from math import sqrt
from re import findall


def _tokens(text: str) -> Counter[str]:
    return Counter(token.lower() for token in findall(r"[a-zA-Z0-9_]+", text))


def cosine_similarity(left: str, right: str) -> float:
    left_vec = _tokens(left)
    right_vec = _tokens(right)
    if not left_vec or not right_vec:
        return 0.0
    numerator = sum(left_vec[token] * right_vec[token] for token in set(left_vec) | set(right_vec))
    left_norm = sqrt(sum(value * value for value in left_vec.values()))
    right_norm = sqrt(sum(value * value for value in right_vec.values()))
    return numerator / max(left_norm * right_norm, 1e-9)
