from typing import List

import numpy as np


def sigmoid(score: float, k: float = 2.0) -> float:
    return 2 / (1 + np.exp(-k * score)) - 1


def sigmoid_sum_score(scores: List[float] | np.ndarray, k: float = 2.0) -> float:
    if len(scores) == 0:
        return 0.0
    if isinstance(scores, list):
        scores = np.array(scores)
    return sigmoid(float(np.sum(scores)), k)


def sigmoid_max_score(scores: List[float] | np.ndarray, k: float = 2.0) -> float:
    if len(scores) == 0:
        return 0.0
    if isinstance(scores, list):
        scores = np.array(scores)
    return sigmoid(float(np.max(scores)), k)


def weighted_mean_score(
    scores: List[float] | np.ndarray,
    enable_count_factor: bool = False,
    k: float = 0.1,
    n0: float = 2.0,
) -> float:
    if len(scores) == 0:
        return 0.0
    if isinstance(scores, list):
        scores = np.array(scores)

    sum_scores = np.sum(scores)
    weighted_mean = 0.0 if sum_scores == 0 else float(np.sum(scores ** 2) / sum_scores)
    if not enable_count_factor:
        return weighted_mean

    count_factor = 1 / (1 + np.exp(-k * (len(scores) - n0)))
    return float(weighted_mean * count_factor)

