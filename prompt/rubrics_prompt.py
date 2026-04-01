import pandas as pd

def classification_rubrics_formatter(df: pd.DataFrame, group_names: list[str], cluster_col: str, hint: str, n_clusters: int):
    items = df[cluster_col].tolist()
    items_str = '\n'.join([f'{i}. {item}' for i, item in enumerate(items)])

    user_instruction = (
        "Below are several text samples (each with an ID) and a list of group names.\n\n"
        "Your task is to analyze them together with the given task description "
        "and write a concise but comprehensive rubric that describes:\n"
        "1. The main semantic dimensions that distinguish different groups.\n"
        "2. Clear criteria for assigning a sample to each group.\n"
        "3. Key signals or patterns that define cluster boundaries.\n\n"
        "The rubric should be abstract and generalizable."
        "Use one sentence to describe each group name."
        "Do NOT mention specific sample IDs in the rubric. "
        "Do NOT cluster the items directly. "
        "Instead, describe the grouping principles.\n\n"
        f"Task / Hint:\n{hint}\n\n"
        "Text Samples:\n"
        f"{items_str}\n\n"
        "Group Names:\n"
        f"{group_names}\n\n"
        "Output only the rubric description as plain text."
        "Avoid criteria that would cause most samples to fall into a middle category.\n\n"
    )

    sys_instruction = (
        "You are an expert in semantic data analysis. "
        "You are skilled at identifying latent dimensions and writing clear classification rubrics."
    )

    return [
        {"role": "system", "content": sys_instruction},
        {"role": "user", "content": user_instruction}
    ]