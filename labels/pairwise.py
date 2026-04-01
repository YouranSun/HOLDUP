import pandas as pd
import numpy as np
import pickle
import os
import random
import json

from pydantic import BaseModel, conlist, conint
from typing import List
from collections import defaultdict


import lotus
from lotus.settings import settings
from prompt.label_clustering_prompt import label_clustering_formatter, label_similar_pairs_formatter, label_pair_formatter
from utils import safe_json_loads, sample_by_constraints, sample_zipfian, cosine_sim, sample_with_rng, hash_df

class UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))

    def find(self, x):
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, x, y):
        rx, ry = self.find(x), self.find(y)
        if rx != ry:
            self.parent[ry] = rx

def dump_cache_dict(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)

def load_cache_dict(path):
    if not os.path.exists(path):
        return {}
    with open(path, "rb") as f:
        cache = pickle.load(f)
    if not isinstance(cache, dict):
        raise ValueError("cache must be a dict")
    return cache

def get_clustering_assignment(
    samples: list[pd.DataFrame],
    cluster_col: str,
    n_clusters: int,
    hint: str,
    model: lotus.models.LM,
):
    messages = []
    for i in range(0, len(samples)):
        message = label_clustering_formatter(samples[i], n_clusters, cluster_col, hint)
        messages.append(message)
    lm_output = model(messages, show_progress_bar=True)
    clustering_lists = []
    for i in range(0, len(samples)):
        try:
            clusters = safe_json_loads(lm_output.outputs[i])
            if len(clusters) != len(samples[i]):
                clusters = None
        except Exception as e:
            print(f"[cluster-trial] parse error: {e} | raw={lm_output.outputs[0][:10]}")
            clusters = None
        if clusters is not None:
            for j in range(len(clusters)):
                if clusters[j] < 0 or clusters[j] >= n_clusters:
                    clusters[j] = -1
        clustering_lists.append(clusters)
    return clustering_lists

def get_similar_pairs(
        samples: list[pd.DataFrame],
        cluster_col: str,
        hint: str,
        model: lotus.models.LM,
        gt_names: list[str] = None):

    if len(samples) == 0:
        return []

    class SimilarPairs(BaseModel):
        pairs: List[conlist(conint(ge=0, le=len(samples[0])-1), min_length=2, max_length=2)]

    response_format = {
        "type": "json_schema",
        "json_schema": {
            "name": "response",
            "schema": SimilarPairs.model_json_schema()
        }
    }

    messages = []
    for i in range(0, len(samples)):
        message = label_similar_pairs_formatter(samples[i], cluster_col, hint)
        # print(message)
        messages.append(message)
    # lm_output = model(messages, show_progress_bar=True, temperature=0, response_format=response_format)
    lm_output = model(messages, show_progress_bar=True, temperature=0, response_format=response_format)
    similar_pairs_lists = []
    for i in range(0, len(samples)):
        # try:
        #     similar_pairs = json.loads(lm_output.outputs[i])["pairs"]
        # except Exception as e:
        #     print(lm_output.outputs[i])
        #     similar_pairs = None
        try:
            similar_pairs = safe_json_loads(lm_output.outputs[i])
        except Exception as e:
            similar_pairs = None
        similar_pairs_lists.append(similar_pairs)

    return similar_pairs_lists

def get_single_labels(
    samples: list[pd.DataFrame],
    cluster_col: str,
    hint: str,
    model: lotus.models.LM,
    gt_names = None,
):
    messages = []
    for i in range(0, len(samples)):
        sample = samples[i]
        texts = sample[cluster_col].tolist()
        message = label_pair_formatter(texts[0], texts[1], hint)
        messages.append(message)
    
    lm_output = model(messages, show_progress_bar=True)

    labels = []
    for i in range(len(samples)):
        sample = samples[i]
        raw_output = lm_output.outputs[i]
        try:
            result = int(raw_output)
        except Exception as e:
            result = -1
        if result != -1:
            idx_map = sample.index.tolist()
            print(idx_map[0], idx_map[1], result)
            labels.append((idx_map[0], idx_map[1], result))
    
    return labels

def pairwise_labels_from_clustering(df: pd.DataFrame, model: lotus.models.LM, constraints, **cfg):
    n = len(df)
    cluster_col = cfg["cluster_col"]
    n_clusters = min(cfg["n_clusters"], n)
    hint = cfg["hint"]
    rng = cfg.get("rng", np.random.default_rng(42))

    n_samples = cfg["n_samples"]
    last_n_samples = cfg.get("last_n_samples", 0)
    sample_size = min(cfg.get("sample_size", 20), n)
    use_constraints = cfg.get("use_constraints", False)
    print(f"cache: {hash_df(df)}")
    constraints_cache = os.path.join("cache", str(hash_df(df)) + "-clustering.pkl")

    true_label_col = cfg["true_label_col"]

    labels = []

    cache = load_cache_dict(constraints_cache)
    all_samples, all_clusterings = cache.get("all_samples", []), cache.get("all_clusterings", [])

    if last_n_samples == 0 and use_constraints == False:
        all_samples = []
        all_clusterings = []

    new_samples = []
    while len(all_samples) + len(new_samples) < n_samples:
        sample = sample_by_constraints(df=df, constraints=constraints, sample_size=sample_size, rng=rng)
        new_samples.append(sample)
    new_clusterings = get_clustering_assignment(samples=new_samples, cluster_col=cluster_col, n_clusters=n_clusters, hint=hint, model=model)
    all_samples.extend(new_samples)
    all_clusterings.extend(new_clusterings) 
    dump_cache_dict(constraints_cache,
        {"all_samples": all_samples, "all_clustering": all_clusterings})

    new_clusterings, new_samples = all_clusterings[last_n_samples:n_samples], all_samples[last_n_samples:n_samples]


    corr = [[0, 0], [0, 0]]

    for clustering, sample in zip(new_clusterings, new_samples):
        if clustering is None:
            continue

        print(clustering)

        idx_map = sample.index.tolist()

        for a in range(len(idx_map)):
            for b in range(a + 1, len(idx_map)):
                i_idx, j_idx = idx_map[a], idx_map[b]
                if clustering[a] == -1 or clustering[b] == -1:
                    continue
                val = (clustering[a] == clustering[b])

                labels.append((i_idx, j_idx, val))

                is_true = (sample[true_label_col][i_idx] == sample[true_label_col][j_idx])
                corr[val][is_true] += 1
    return labels

def pairwise_labels_from_pairs(df: pd.DataFrame, model: lotus.models.LM, constraints, **cfg):    
    n = len(df)
    cluster_col = cfg["cluster_col"]
    n_clusters = min(cfg["n_clusters"], n)
    hint = cfg["hint"]
    rng = cfg.get("rng", np.random.default_rng(42))

    n_samples = cfg["n_samples"]
    last_n_samples = cfg.get("last_n_samples", 0)
    sample_size = min(cfg.get("sample_size", 20), n)
    use_constraints = cfg.get("use_constraints", False)
    print(f"cache: {hash_df(df)}")
    constraints_cache = os.path.join("cache", str(hash_df(df)) + ".pkl")

    true_label_col = cfg["true_label_col"]

    labels = []

    cache = load_cache_dict(constraints_cache)
    all_samples, all_pairs = cache.get("all_samples", []), cache.get("all_pairs", [])

    if last_n_samples == 0 and use_constraints == False:
        all_samples = []
        all_pairs = []

    new_samples = []
    while len(all_samples) + len(new_samples) < n_samples:
        sample = sample_by_constraints(df=df, constraints=constraints, sample_size=sample_size, rng=rng)
        new_samples.append(sample)
    new_pairs = get_similar_pairs(samples=new_samples, cluster_col=cluster_col, hint=hint, model=model, gt_names=cfg["gt_names"])
    all_samples.extend(new_samples)
    all_pairs.extend(new_pairs) 
    dump_cache_dict(constraints_cache,
        {"all_samples": all_samples, "all_pairs": all_pairs})

    new_pairs, new_samples = all_pairs[last_n_samples:n_samples], all_samples[last_n_samples:n_samples]


    corr = [[0, 0], [0, 0]]

    for similar_pairs, sample in zip(new_pairs, new_samples):
        if similar_pairs is None:
            continue

        idx_map = sample.index.tolist()
        
        if cfg.get("type_label", None) == "no_transitive_closure":
            for a in range(len(idx_map)):
                for b in range(a + 1, len(idx_map)):
                    i_idx, j_idx = idx_map[a], idx_map[b]
                    val = ([a, b] in similar_pairs) or ([b, a] in similar_pairs)
                    labels.append((i_idx, j_idx, val))
                    is_true = (sample[true_label_col][i_idx] == sample[true_label_col][j_idx])
                    corr[val][is_true] += 1
        else:
            uf = UnionFind(len(sample))

            for pair in similar_pairs:
                if type(pair) is not list:
                    import pdb
                    pdb.set_trace()
                    continue
                pair = [x for x in pair if type(x) == int and x >= 0 and x < len(sample)]
                if len(pair) >= 2:
                    for x in pair[1:]:
                        uf.union(pair[0], x)

            for a in range(len(idx_map)):
                for b in range(a + 1, len(idx_map)):
                    i_idx, j_idx = idx_map[a], idx_map[b]
                    val = (uf.find(a) == uf.find(b))

                    labels.append((i_idx, j_idx, val))

                    is_true = (sample[true_label_col][i_idx] == sample[true_label_col][j_idx])
                    corr[val][is_true] += 1

    return labels

def pairwise_labels_from_single(df: pd.DataFrame, model, **cfg):
    n = len(df)
    cluster_col = cfg["cluster_col"]
    n_clusters = min(cfg["n_clusters"], n)
    hint = cfg["hint"]
    rng = cfg.get("rng", np.random.default_rng(42))

    n_samples = cfg["n_samples"]
    last_n_samples = cfg.get("last_n_samples", 0)
    sample_size = min(cfg.get("sample_size", 20), n)
    use_constraints = cfg.get("use_constraints", False)
    print(f"cache: {hash_df(df)}")
    constraints_cache = os.path.join("cache", str(hash_df(df)) + "-single.pkl")

    true_label_col = cfg["true_label_col"]

    labels = []

    cache = load_cache_dict(constraints_cache)
    all_samples, all_pairs = cache.get("all_samples", []), cache.get("all_pairs", [])

    if last_n_samples == 0 and use_constraints == False:
        all_samples = []
        all_pairs = []

    if len(all_samples) == 0:
        new_samples = []
        for x in range(len(df)):
            for y in range(x + 1, len(df)):
                sample = df.iloc[[x, y]]
                new_samples.append(sample)
        # while len(all_samples) + len(new_samples) < n_samples:
            # sample = df.sample(2)
            # new_samples.append(sample)
        new_pairs = get_single_labels(samples=new_samples, cluster_col=cluster_col, hint=hint, model=model, gt_names=cfg["gt_names"])
        all_samples.extend(new_samples)
        all_pairs.extend(new_pairs) 
        dump_cache_dict(constraints_cache,
            {"all_samples": all_samples, "all_pairs": all_pairs})

        # new_pairs, new_samples = all_pairs[last_n_samples:n_samples], all_samples[last_n_samples:n_samples]

        corr = [[0, 0], [0, 0]]
        for similar_pair in new_pairs:
            x, y, val = similar_pair
            is_true = (df[true_label_col][x] == df[true_label_col][y])
            corr[val][is_true] += 1

        # print(new_pairs[:10], (corr[0][0] + corr[1][1]) / len(new_pairs))
        return new_pairs
    else:
        return []