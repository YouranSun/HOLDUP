## Semantic Data Processing with Holistic Data Understanding

Implementation of semantic operators are of limited accuracy due to lack of holistic data understanding. In existing systems, semantic operators often process each data record independently using an LLM, without considering data context, only leveraging LLM’s dataset-agnostic interpretation of the user-provided task.

We propose `HoldUp`, a new method for semantic data processing with holistic data understanding, which processes records jointly, leveraging cross-record relationships to correctly interpret the task within the data context. We develop a novel clustering algorithm to identify the latent structure within the dataset through judicious use of LLMs, and clustering-based classification and scoring methods to perform these two tasks with high accuracy.

## Getting started

Check `HOLDUP.py` for examples:

```py
holdup(dataset_name="ag_news_classification", task_name="classification", budget = 0.5)
```

where `dataset_name` denotes the name of dataset (see [Setting up a dataset](#setting-up-a-dataset)), `task_name` is one of `["classification", "scoring", "clustering"]`, and `budget` is either a float number or `inf` denoting no budget limit.

Run the first line go get:
```text
[Accuracy] A=0.9500  A_clu=0.9500 A_scr=0.9283
[Cost] LMStats.TotalUsage(n_calls=1404, prompt_tokens=2889566, completion_tokens=142273, total_tokens=3031839, total_cost=0.4000748999999999)
```

## Setting up the dataset

Set up your dataset in the following format (see `example_datasets.py`):

```py
"dataset_name": {
    "param_name_1": "param_value_1",
    ...
},
```

with the following parameters needed:

|Parameter|Meaning|Classification|Scoring|Clustering|
|---|---|---|---|---|
|`path`|Path to the dataset file|✅️|✅️|✅️|
|`cluster_col`|Column to operate on|✅️|✅️|✅️|
|`hint`|Task prompt|✅️|✅️|✅️|
|`gt_names`|List of class labels|✅️|✅️|❌|