import string

def compare_clusters_formatter(
    scoring_goal: str,
    datapoints_a: list[str],
    datapoints_b: list[str],
) -> list[dict]:
    cluster_a_text = "\n".join(f"- {x}" for x in datapoints_a)
    cluster_b_text = "\n".join(f"- {x}" for x in datapoints_b)

    sys_instruction = (
        "You are an expert in semantic text comparison.\n"
    )

    user_instruction = (
        "You are given two groups of items (Group A and Group B).\n"
        f"Goal: {scoring_goal}\n\n"
        "- No explanations or extra text\n"
        "Group A:\n"
        f"{cluster_a_text}\n\n"
        "Group B:\n"
        f"{cluster_b_text}\n\n"
        "Return only 0 or 1."
    )

    return [
        {"role": "system", "content": sys_instruction},
        {"role": "user", "content": user_instruction}
    ]

def assign_scores_cluster_formatter(
    group_names: list[str],
    hint: str,
    datapoints: list[str],
    context: list[list[str]],
) -> list[dict]:

    symbols = list(string.ascii_lowercase + string.ascii_uppercase)
    assert len(group_names) <= len(symbols), "Too many classes for a-zA-Z encoding"

    names_str = "\n\n\n".join(
        [
            f"Score {symbols[i]}:\n {g}"
            for i, g in enumerate(group_names)
        ]
    )

    cluster_text = "\n".join(
        [f"- {x}" for x in datapoints]
    )

    other_groups = "\n\n".join(
        f"Other group #{i+1}:\n" + "\n".join(f"- {x}" for x in g)
        for i, g in enumerate(context) if g
    )

    sys_instruction = (
    )

    user_instruction = (
        "You are an expert in semantic text scoring.\n"
        f"Goal: {hint}\n\n"
        "You are given a group of items with the same scores.\n"
        "Your task is to assign the group to the single most suitable rating.\n\n"
        "RULES:\n"
        "- Output ONLY a single character\n"
        "- No explanations, no extra text\n\n"
        "Class items:\n"
        f"{cluster_text}\n\n"
        "Other groups, each group maps to exactly distinct score, and the score for this group should be different from theirs:\n"
        f"{other_groups}\n\n"
        "Return only the rating."
        "Score semantics:\n"
        f"{names_str}\n\n"
    )

    return [ {"role": "system", "content": sys_instruction},
            {"role": "user", "content": user_instruction}, ]