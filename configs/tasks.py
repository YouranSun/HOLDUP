import numpy as np

TASKS = {
    "classification": {
        "rng": np.random.default_rng(42),
        "method": "cascading_budget",
        "method_batch": "cluster_names_groundtruth_cluster_extend",
        "sample_size": 80,
        "n_samples": 800,
        "n_cluster_trials": 10,
    },
    "scoring": {
        "rng": np.random.default_rng(42),
        "method": "cascading_budget",
        "method_batch": "scoring_extend",
        "sample_size": 80,
        "n_samples": 800,
        "n_cluster_trials": 10,
    },
    "clustering": {
        "rng": np.random.default_rng(42),
        "method": "cascading_budget",
        "method_batch": "pairwise_gen_labels_extend",
        "sample_size": 80,
        "n_samples": 800,
        "n_cluster_trials": 10,
    },
}