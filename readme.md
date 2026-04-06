## Semantic Data Processing with Holistic Data Understanding


In existing data systems, semantic operators often process each data record independently using an LLM, without considering data context, thus are of limited accuracy due to lack of holistic data understanding.

We propose `HOLDUP`, a new method for semantic data processing with holistic data understanding, which processes records jointly, leveraging cross-record relationships to correctly interpret the task within the data context. We develop a novel clustering algorithm to identify the latent structure within the dataset through judicious use of LLMs, and clustering-based classification and scoring methods to perform these two tasks with high accuracy. `HOLDUP` is presented in the paper [Semantic Data Processing with Holistic Data Understanding](https://arxiv.org/abs/2604.02655).

## Overview

In HOLDUP, we show that an important subset of real-world tasks require holistic data understanding and are not well-supported by
existing semantic operator implementations. We propose a novel operator, that performs classification, scoring and clustering with high accuracy. We develop a novel clustering algorithm and clustering-based classification and scoring methods.We present extensive experimental results on 15 real-world
datasets, showing HOLDUP outperforms existing solutions,
providing on average 14% and up to 33% higher accuracy
for classification across datasets and up to 30% for scoring
and clustering with comparable costs.

The following figure shows the accuracy results of HoldUp on classification tasks across 10 real-world datasets.

<img src="examples/classification_acc.png"></img>


## Installation

To set up the environment:

```bash
conda create -n HOLDUP python=3.10
conda activate HOLDUP requirements.txt
```

To set up the LLM, use `dotenv` to indicate the API key.

* For the cheaper model, set the variable `API_KEY_CHEAP`;

* For the cheaper model, set the variable `API_KEY_EXPENSIVE`.

#### Defining other types of LLMs to Use

`HOLDUP` uses LiteLLM interface which supports most LLM providers. To use other providers, simply configure the corresponding API keys and model names following LiteLLM's conventions.

If more parameters are needed for specific providers, update Lines 30-48 of [expr/experiment.py](expr/experiment.py).

## Getting started

Check [HOLDUP.py](HOLDUP.py) for examples:

```py
holdup(dataset_name="ag_news_classification", task_name="classification", model_cheap="azure/gpt-4.1", model_expensive="azure/gpt-4.1-nano", budget = 0.5)
```

where:
* `dataset_name` denotes the name of dataset (see [Setting up other datasets](#setting-up-other-datasets)).

* `task_name` is one of `["classification", "scoring", "clustering"]`.

* `model_cheap` and `model_expensive` are the two proxy LLMs, where `model_expensive` is expeted to be more accurate and expensive.

* `budget` is either a float number or `inf` denoting no budget limit.

Run the first line go get:
```text
[Accuracy] A=0.9500  A_clu=0.9500 A_scr=0.9283
[Cost] LMStats.TotalUsage(n_calls=1404, prompt_tokens=2889566, completion_tokens=142273, total_tokens=3031839, total_cost=0.4000748999999999)
```

## Setting up other datasets

Set up a dataset in the following format (see [configs/example_datasets.py](configs/example_datasets.py)):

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
|`scoring_goal`|Comparison prompt for scoring|❌|✅️|❌|
|`gt_names`|List of class labels|✅️|✅️|❌|

**Evaluation**

To obtain the accuracies `A`, `A_scr` and `A_clu`, provide a parameter named `true_label_col` (column containing ground truths labels). For classification and clustering tasks, set `factorize=True` if the ground truth column contains strings of class names in `gt_names` (there's no need to set it, if the ground truth column contains indices with respect to the ground truth classes list `gt_names`).

The definitions of `A`, `A_scr` and `A_clu` can be find in Sec. 2.1 and Sec. 6.1 of [our paper](https://arxiv.org/abs/2604.02655).

## Experiment dataset prompts

[configs/example_datasets.py](configs/example_datasets.py) includes the settings of other datasets used in the paper in `OTHER_DATASETS`.

## Reference and citation

[Youran Sun, Sepanta Zeighami, Bhavya Chopra, Shreya Shankar, Aditya G. Parameswaran. "Semantic Data Processing with Holistic Data Understanding."](https://arxiv.org/abs/2604.02655)

@article{sun2026semanticdataprocessingholistic, title={Semantic Data Processing with Holistic Data Understanding}, author={Youran Sun and Sepanta Zeighami and Bhavya Chopra and Shreya Shankar and Aditya G. Parameswaran}, journal={arXiv preprint arXiv:2604.02655}, year={2026}}