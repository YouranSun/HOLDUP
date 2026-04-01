def aggregate_group_name_formatter(datapoints: list[str], hint: str):
    system_prompt = (
        "You are an expert in semantic clustering and category labeling. "
        "Your task is to generate a concise and accurate label for a cluster of items. "
        "Keep the label specific, and informative."
        "Do not explain your reasoning. Only output the label."
    )

    user_prompt = (
        f"Clustering task description:\n{hint}\n\n"
        "Items in the same cluster:\n"
        + "\n".join(f"- {x}" for x in datapoints)
        + "\n\nProvide a single label that best represents this cluster."
    )

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]