import random
import string

def assign_group_names_topk_formatter(group_names: list[str], hint: str, datapoint: str, rubrics: str=None, k: int = 5) -> list[dict]:
    names_str = "\n\n\n".join([f"Cluster {i}:\n {g}" for i, g in enumerate(group_names)])

    sys_instruction = (
    )
    user_instruction = (
        "You are an expert in semantic text classification.\n"
        f"Goal: {hint}\n RULES:\n"
        f"Given an item, output the top-{k} related cluster indices.\n\n"
        f"- Output ONLY a JSON array of {k} integers"
        f"- Each of the integers should be in [0, {len(group_names)-1}], no repeats, sorted by relevance.\n"
        "- No explanations.\n\n"
        # "Example:\n"
        # "Input: 'A paper about deep learning for image recognition.'\n"
        # "Output: [0, 3, 1, 2]\n\n"
        "Clusters:\n"
        f"{names_str}\n\n"
        f"Item:\n{datapoint}\n\nReturn only the JSON array of {k} cluster indices. REMEMBER that each item in the array must be one of the integers in {{{0, 1, 2, ..., {len(group_names) - 1} }}}, and do not repeat."
    )

    if rubrics is not None:
        user_instruction = f"Rubrics: {rubrics}\n\n" + user_instruction

    return [
        {"role": "system", "content": sys_instruction},
        {"role": "user", "content": user_instruction},
    ]

def assign_group_names_batch_formatter(group_names: list[str], hint: str, datapoints: list[str]) -> list[dict]:
    names_str = "\n\n\n".join([f"Cluster {i}:\n {g}" for i, g in enumerate(group_names)])
    data_str = "\n\n\n".join([f"Datapoint {i}: \n {d}" for i, d in enumerate(datapoints)])

    sys_instruction = (
        "You are an expert in semantic text classficiation.\n"
        f"Goal: {hint}\n RULES:\n"
        f"Given an item, output the most related class index.\n\n"
        f"- Output ONLY a JSON array of {len(datapoints)} integers"
        f"- Each of the integers should be in [0, {len(group_names)-1}], no repeats, sorted by relevance.\n"
        "- No explanations.\n\n"
        f"{names_str}\n\n"
    )
    user_instruction = f"Item:\n{data_str}\n\nReturn only the JSON array of {len(datapoints)} cluster indices. REMEMBER that each item in the array must be one of the integers in {{{0, 1, 2, ..., {len(group_names) - 1} }}}, and do not repeat."

    return [
        {"role": "system", "content": sys_instruction},
        {"role": "user", "content": user_instruction},
    ]


def assign_group_names_topk_few_shot_formatter(group_names: list[str], hint: str, datapoint: str, samples: list[str], labels_sample, k: int = 1) -> list[dict]:
    names_str = "\n\n\n".join([f"Cluster {i}:\n {g}" for i, g in enumerate(group_names)])
    sample_str = "\n\n\n".join([f"Datapoint: {sample}\n Name: {group_names[label]}\n Output: [{label}]" for sample, label in zip(samples, labels_sample)])

    sys_instruction = (
        "You are an expert in semantic text classification.\n"
        f"Goal: {hint}\n RULES:\n"
        f"Given an item, output the top-{k} related class indices.\n\n"
        f"- Output ONLY a JSON array of {k} integers"
        f"- Each of the integers should be in [0, {len(group_names)-1}], no repeats, sorted by relevance.\n"
        "- No explanations.\n\n"
        "Example:\n"
        f"{sample_str}\n\n"
        "Classes:\n"
        f"{names_str}\n\n"
    )


    # user_instruction = f"Item:\n{datapoint}\n\nReturn only the JSON array of {k} cluster names."
    user_instruction = f"Item:\n{datapoint}\n\nReturn only the JSON array of {k} cluster indices. REMEMBER that each item in the array must be one of the integers in {{{0, 1, 2, ..., {len(group_names) - 1} }}}, and do not repeat."
    # user_instruction = f"Item:\n{datapoint}\n\n"
    # print("sys: ", len(sys_instruction) - len(labels_str), "usr: ", len(user_instruction) - len(datapoint), "names: ", len(labels_str), "datapoint: ", len(datapoint), "hint: ", len(hint), hint)

    return [
        {"role": "system", "content": sys_instruction},
        {"role": "user", "content": user_instruction},
    ]

def assign_group_names_formatter(
    group_names: list[str],
    hint: str,
    datapoint: str,
    rubrics: str=None,
    samples: list[str]=None
) -> list[dict]:
    sys_instruction = (
         "You are a helpful assistant that is good at processing data."
    )

    names_str = '\n'.join([(str)(i) + ". " + group_names[i] for i in range(len(group_names))])

    user_instruction = f""" 
        You are given a text classification task.
        Goal: {hint}
        RULES:
        Given an item, output the most related class index.
        Output ONLY an integer index, in [0, {len(group_names)-1}].
        No explanations.
        Class labels: {names_str}
        Here is the text: {datapoint}
    """

    if rubrics is not None:
        user_instruction = f"Rubrics: {rubrics}\n\n" + user_instruction
    
    if samples is not None:
        samples_str = f"Here are other sample records to help you identify the class boundaries: \n" + "\n".join(samples)
        user_instruction = user_instruction + "\n\n" + samples_str

    return [ {"role": "system", "content": sys_instruction},
            {"role": "user", "content": user_instruction}, ]

def assign_group_names_few_shot_formatter(
    group_names: list[str],
    hint: str,
    datapoint: str,
    samples: list[str],
    labels_sample,
) -> list[dict]:

    symbols = list(string.ascii_lowercase + string.ascii_uppercase)
    assert len(group_names) <= len(symbols), "Too many classes for a-zA-Z encoding"

    names_str = "\n\n\n".join([f"Class {symbols[i]}:\n {g}" for i, g in enumerate(group_names)])

    if samples:
        sample_str = "\n\n\n".join(
            [
                f"Datapoint: {sample}\n"
                f"Name: {group_names[label]}\n"
                f"Output: {symbols[label]}"
                for sample, label in zip(samples, labels_sample)
            ]
        )
    else:
        sample_str = ""

    sys_instruction = (
        "You are an expert in semantic text classification.\n"
    )

    user_instruction = (
        f"Goal: {hint}\n"
        "RULES:\n"
        "Given an item, output the most related class symbol.\n\n"
        f"- Output ONLY one character in [{symbols[0]}, {symbols[len(group_names)-1]}].\n"
        "- No explanations.\n\n"
        "Examples:\n"
        f"{sample_str}\n\n"
        f"Item:\n{datapoint}\n\n"
        "Classes:\n"
        f"{names_str}\n\n"
        "Return only the one character, the class symbol."
    )

    return [ {"role": "system", "content": sys_instruction},
            {"role": "user", "content": user_instruction}, ]

def assign_group_names_cluster_formatter(
    group_names: list[str],
    hint: str,
    datapoints: list[str],
) -> list[dict]:

    symbols = list(string.ascii_lowercase + string.ascii_uppercase)
    assert len(group_names) <= len(symbols), "Too many classes for a-zA-Z encoding"

    names_str = "\n\n\n".join(
        [
            f"Class {symbols[i]}:\n {g}"
            for i, g in enumerate(group_names)
        ]
    )

    cluster_text = "\n".join(
        [f"- {x}" for x in datapoints]
    )

    sys_instruction = (
        "You are an expert in semantic text classification.\n"
        f"Goal: {hint}\n\n"
        "You are given a class of multiple related items.\n"
        "Your task is to assign the items to the single most relevant class symbol.\n\n"
        "RULES:\n"
        "- Output ONLY a single character\n"
        "- No explanations, no extra text\n\n"
        "- Output _ if none of the classes meaningfully apply to the majority of datapoints.\n"
        "- If both a large and a small domain are applicable, use the smaller one.\n\n"
        "STEPS:\n"
        "- First, consider each datapoint in the cluster individually and determine which candidate class it best matches.\n"
        "- Then, choose the class that matches the majority of datapoints.\n"
        "- Ignore outliers instead of forcing them into a general concept.\n\n"
    )

    user_instruction = (
        "Class items:\n"
        f"{cluster_text}\n\n"
        "Return only the class symbol."
        "Classes:\n"
        f"{names_str}\n\n"
    )

    return [ {"role": "system", "content": sys_instruction},
            {"role": "user", "content": user_instruction}, ]


def assign_group_names_topk_cluster_formatter(group_names: list[str], hint: str, datapoints: list[str], k: int = 1, negatives: list[str] = None) -> list[dict]:
    names_str = "\n\n\n".join( [f"Cluster {i}:\n {g}" for i, g in enumerate(group_names)] )
    cluster_text = "\n".join( [f"- {x}" for x in datapoints] )
    sys_instruction = ( "You are an expert in semantic text classfication.\n"
        f"Goal: {hint}\n\n" "You are given a class of multiple related items.\n"
        f"Your task is to assign the classify to the top-{k} most relevant class indices.\n\n"
        # f"You can also output less than {k} indices if you think the rest are irrelevant.\n\n"
        "RULES:\n" f"- Output ONLY a JSON array of {k} integers\n"
        f"- Each integer must be in [0, {len(group_names) - 1}]\n"
        "- No repeats, sorted by relevance\n"
        "- No explanations\n\n"
        "- If a both a large and a small domain are applicable, use the smaller one.\n"
        "STEPS:\n"
        "- First, consider each datapoint in the cluster individually and determine which candidate class it best matches.\n"
        "- Then, select the class(es) that match the majority of datapoints as the final output.\n"
        "- Don't try to use a general concept to include the outliers; instead, ingnore them and only consider the majority.\n"
        "Classes:\n" f"{names_str}\n\n" )
    user_instruction = ( "Class items:\n" f"{cluster_text}\n\n"
        f"Return only the JSON array of no more than {k} cluster indices."
    )
    if negatives is not None:
        user_instruction = user_instruction + "Negative examples (not relevant to the class):\n" + "\n".join(negatives) + "\n\n"
    return [ {"role": "system", "content": sys_instruction},
            {"role": "user", "content": user_instruction}, ]