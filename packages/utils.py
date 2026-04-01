import pandas as pd
import numpy as np

def stratified_sample_with_replacement(df: pd.DataFrame, category_col: str, sample_size: int, rng: np.random.Generator):
    if sample_size >= len(df):
        sample = df.copy()
        return sample
    parts = []
    n_per_category = sample_size // df[category_col].nunique()
    print("sample_size:", sample_size, "n_clusters: ", df[category_col].unique(), "n_per_category", n_per_category)
    for cat, group in df.groupby(category_col):
        idx = rng.choice(len(group), size=min(n_per_category, len(group)))
        parts.append(group.iloc[idx])
    return pd.concat(parts)

def get_multiple_samples(df: pd.DataFrame, n_samples: int, category_col: str, sample_size: int, rng: np.random.Generator):
    samples = []
    for i in range(0, n_samples):
        if category_col is None:
            sample = df.sample(
                n=sample_size,
                replace=True,
                random_state=rng.integers(0, 1 << 32)
            ).reset_index(drop=True)
        else:
            sample = stratified_sample_with_replacement(df, category_col, sample_size, rng=rng)
        samples.append(sample)

    return samples

def sample_by_random_clusters(df, ref_labels, sample_size, rng: np.random.Generator):
    labels = np.array(ref_labels)
    unique_clusters = np.unique(labels)

    # Step 1: random choose clusters
    k = min(5, len(unique_clusters))
    chosen_clusters = rng.choice(unique_clusters, size=k, replace=False)

    # Step 2: collect samples belonging to these clusters
    mask = np.isin(labels, chosen_clusters)
    candidate_indices = df.index[mask]

    # Step 3: random sample from the candidate pool
    sample_size = min(sample_size, len(candidate_indices))
    sampled_indices = rng.choice(candidate_indices, size=sample_size, replace=False)

    return df.loc[sampled_indices]