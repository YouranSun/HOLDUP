import re
from typing import Any
import json

import pandas as pd

def open_ended_inference_formatter(item: str, hint: str):
    """
    Format a user message prompting the LLM to classify a text into the best class 
    for an open-ended inference task.

    Args:
        text (str): The input text to classify.
        type_of_task (str): The type of classification task (e.g., sentiment, topic, intent).

    Returns:
        list: [{"role": "system", "content": ...}, {"role": "user", "content": ...}]
    """

    sys_instruction = f"""
You are an expert classifier.

Your task is to read the provided text and classify it to the **best possible {hint} class**.
Return your answer as **only the class name**, without explanations, extra text, or formatting.
"""

    user_instruction = f"""Open-Ended Inference Prompt Template
Text: {item}

Classify the text to the best {hint} class."""

    return [
        {"role": "system", "content": sys_instruction},
        {"role": "user", "content": user_instruction},
    ]

def aggregate_name_by_freq_formatter(
    subsets,
    hint: str,
    n_clusters: int,
):
    """
    Construct the exact aggregation prompt described in the paper:
    - Flatten all subsets S_U, S_{U-1}, ..., S_1 into the prompt.
    - Ask LLM to aggregate into exactly num_cluster_class classes.
    - NOT doing LLM call here, only preparing messages.

    Args:
        subsets: list of subsets [S_U, S_{U-1}, ..., S_1]
        type_of_task: e.g. "topic", "intent", "semantic label"
        num_cluster_class: number of output classes to cluster into

    Returns:
        messages: list of OpenAI-style messages
    """

    # ---- system message ----
    sys_instruction = f"""
You are an expert at aggregating noisy semantic predictions into a fixed number of clean classes.
Your job is to read all provided subsets and derive exactly {n_clusters} coherent classes.
You must output ONLY a JSON list of class names, with exactly {n_clusters} elements.
Do NOT output explanations.
"""

    # ---- build the subset block ----
    lines = [f"{hint} List:"]
    # subsets are S_U, S_{U-1}, ..., S_1
    # We label them in the same order
    total = len(subsets)
    for i, subset in enumerate(subsets):
        k = total - i  # S_k
        subset_items = " ".join(subset)
        lines.append(f"S{k}  {subset_items}")

    subset_block = "\n".join(lines)

    # ---- user message ----
    user_instruction = f"""
Aggregation Prompt Template

{subset_block}

Aggregate the {hint} List into {n_clusters} classes.

Requirements:
- Output must contain EXACTLY {n_clusters} classes.
- Output format must be a JSON array of class names.
Example:
["class1", "class2", ..., "class{n_clusters}"]

Only output the JSON array. Nothing else.
"""

    return [
        {"role": "system", "content": sys_instruction},
        {"role": "user",   "content": user_instruction},
    ]

def generate_potential_labels_few_shot_formatter(
    items: list[str],
    given_labels: list[str],
):
    # 让模型行为稳定
    sys_instruction = (
        "You are an expert at text classification and label suggestion. "
        "Your task is to examine a list of sentences and determine whether each sentence "
        "matches any of the provided labels. For sentences that do not match any existing label, "
        "you must create new, meaningful, human-readable labels. "
        "Never generate placeholder or meaningless labels."
    )

    # 格式化 items 和 labels（逐行形式最稳定）
    items_text = "\n".join(f"- {s}" for s in items)
    labels_text = "\n".join(f"- {l}" for l in given_labels)

    user_instruction = f"""\
Below are the existing labels and the input sentences.

Rules:
- The new label MUST be human-readable and semantically meaningful.
- DO NOT return meaningless labels like "new_label_1", "unknown_topic_1", etc.
- Return ONLY the newly generated labels.
- The output MUST be a JSON array (list of strings). No explanations. No extra text.

Existing Labels:
{labels_text}

Sentences:
{items_text}

Return ONLY a JSON array.
"""

    return [
        {"role": "system", "content": sys_instruction},
        {"role": "user",   "content": user_instruction},
    ]

def aggregate_name_formatter(label_list, n_clusters):
    # System 层定义模型行为（更稳定）
    sys_instruction = (
        "You are an expert in semantic label merging. Your task is to analyze a list of labels "
        "and merge similar or redundant labels into a concise set of representative labels. "
        "You must consider synonyms, phrasing variations, and semantically overlapping concepts. "
        "Do not generate placeholder or meaningless labels."
    )

    # Format label list：逐行最稳定
    label_text = "\n".join(f"- {l}" for l in label_list)

    # User prompt
    user_instruction = f"""\
Please analyze the provided list of labels and identify entries that are similar, synonymous, or represent the same underlying concept. 
Merge these into single representative labels. 

Requirements:
- You MUST produce EXACTLY {n_clusters} final merged labels.
- The final labels must be meaningful, human-readable, and non-placeholder.
- Do NOT create hierarchical structures or subcategories.
- Do NOT return explanations, descriptions, or metadata.

Here is the list of labels to analyze:
{label_text}

Return ONLY the final simplified labels as a flat JSON array. Example format:
["Label A", "Label B", "Label C"]

Return ONLY the JSON array and nothing else.
"""

    return [
        {"role": "system", "content": sys_instruction},
        {"role": "user",   "content": user_instruction},
    ]

def extend_keyphrase(text: str, hint: str):
    sys_instruction = (
        "You are an expert in extracting concise and meaningful keyphrases from text for use in "
        "LLM-based clustering tasks. Your role is to generate high-quality keyphrases that help "
        "represent the semantic content of each datapoint. The keyphrases will later be aggregated "
        "and merged into cluster labels."
    )

    user_instruction = f"""
You are given a single datapoint along with a description of the clustering task.

Your task is to generate a concise and meaningful keyphrase that captures the core semantic idea of
the datapoint, in a way that is useful for downstream clustering.

Datapoint:
{text}

Clustering Task Description:
{hint}

Requirements:
- It MUST clearly reflect the semantic meaning of the datapoint.
- It SHOULD be suitable for use as an intermediate representation for clustering.
- DO NOT output vague labels such as "general topic" or "miscellaneous".
- Return ONLY the keyphrase, nothing else.
""".strip()

    return [
        {"role": "system", "content": sys_instruction},
        {"role": "user",   "content": user_instruction},
    ]