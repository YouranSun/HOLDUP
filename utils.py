import re, json, math, string
import numpy as np
import pandas as pd
import hashlib
from scipy.optimize import linear_sum_assignment
from lotus.models.lm import LM
from lotus.types import LMStats

def safe_json_loads(s: str):
    try:
        s = re.sub(r'\\(?!["\\/bfnrt])', '', s)
        match = re.search(r'(\[.*\])', s, re.DOTALL)
        if not match:
            raise ValueError("No JSON array found")
        json_str = match.group(1).strip()
        result = json.loads(json_str)
        if not isinstance(result, list):
            raise ValueError(f"Expected list, got {type(result)}")
        return result

    except Exception as e:
        raise ValueError(f"JSON parse error: {e}, raw={s[:10]}...")

def safe_symbol_loads(raw_out: str):
    symbols = string.ascii_lowercase + string.ascii_uppercase
    try:
        s = str(raw_out).strip()

        if s == "_":
            label = -1
        elif len(s) == 1 and s in symbols:
            label = symbols.index(s)
        else:
            label = -1

    except Exception:
        label = -1
    return label

def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

def sample_by_constraints(df, constraints, sample_size, rng: np.random.Generator):
    import sys
    chosen = set()

    while len(chosen) < sample_size:
        x = rng.integers(len(constraints))
        (i, j) = constraints[x]
        chosen.add(i)
        if len(chosen) < sample_size:
            chosen.add(j)

    sample = df.iloc[list(chosen)]
    # sample = df.loc[list(chosen)]
    return sample

def sample_zipfian(df, rank, sample_size, rng: np.random.Generator, alpha=1.0):
    rank = np.array(rank, dtype=float)
    rank = np.maximum(rank, 1e-12)
    weights = 1.0 / (rank ** alpha)
    probs = weights / weights.sum()

    # step 1: 取 prefix
    prefix_ratio = 1.5
    k = min(len(rank), math.ceil(sample_size * prefix_ratio))
    prefix_idx = np.argpartition(rank, k - 1)[:k]

    # step 2: 在 prefix 里 uniform 采样
    sampled_indices = rng.choice(prefix_idx, size=sample_size, replace=False)

    # sampled_indices = rng.choice(df.index, size=sample_size, replace=False, p=probs)
    # sampled_indices = np.argpartition(rank, sample_size - 1)[:sample_size]
    return df.loc[sampled_indices]

def sample_with_rng(df, sample_size, rng):
    sample_size = min(sample_size, len(df))
    return df.sample(sample_size, random_state=rng)

def sample_small_set(
    df: pd.DataFrame,
    category_col: str,
    sample_size: int,
    rng: np.random.Generator,
):
    print(f"sample_small_set rng: {rng}")
    if sample_size >= len(df):
        return df.copy().sort_values(category_col)

    available = {}
    for cat, group in df.groupby(category_col):
        idx = group.index.to_numpy().copy()
        rng.shuffle(idx)
        available[cat] = idx.tolist()

    selected_idx = []
    remaining = sample_size

    while remaining > 0:
        alive = [c for c, v in available.items() if v]
        if not alive:
            break

        rng.shuffle(alive)
        k = len(alive)

        per_cat = remaining // k
        if per_cat == 0:
            per_cat = 1

        for cat in alive:
            if remaining == 0:
                break

            take = min(per_cat, len(available[cat]), remaining)
            if take > 0:
                selected_idx.extend(available[cat][:take])
                available[cat] = available[cat][take:]
                remaining -= take

    result = df.loc[selected_idx]
    return result
    # return df.loc[selected_idx].sort_values(category_col)


def hungarian(W):
    row_ind, col_ind = linear_sum_assignment(-W)

    matching = {}
    for i, j in zip(row_ind, col_ind):
        matching[i] = j

    return matching

def hash_df(df: pd.DataFrame):
    return hashlib.md5(
        pd.util.hash_pandas_object(df, index=True).values.tobytes()
    ).hexdigest()

def is_cheaper(step1: str, models1: list[LM], step2: str, models2: list[LM]):
    cost1, cost2 = 0, 0
    for model in models1:
        cost1 += model.stats.recorded_usage.get(step1 + "-" + model.model, [LMStats.TotalUsage(), None])[0].total_cost
    for model in models2:
        cost2 += model.stats.recorded_usage.get(step2 + "-" + model.model, [LMStats.TotalUsage(), None])[0].total_cost
    print(cost1, cost2)
    return cost1 < cost2

def compute_cost(step: str, models: list[LM]):
    cost = 0
    for model in models:
        cost += model.stats.recorded_usage.get(step + "-" + model.model, [LMStats.TotalUsage(), None])[0].total_cost
    return cost


def best_batch_size(df, k):
    if df is None:
        return max(200, min(400, k * 10))
    return min(len(df), max(200, min(400, k * 10)))