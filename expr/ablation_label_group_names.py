from expr.experiment import Experiment, make_out_label
from labels.group_names import label_group_names_with_hint_lotus
import numpy as np

if __name__ == "__main__":
    for dataset in [# 'ag_news',
                    # 'blurb',
                    'clinc',
                    'dbpedia_14',
                    'massive',
                    'mtop',
                    'goemo',
                    'arxiv_s2s_full_38',
                    'bioRxiv_s2s_full_25',
                    "medRxiv_s2s_full_51",
                    ]:
        expr = Experiment(dataset)
        expr.cfg["rng"] = np.random.default_rng(42)
        expr.cfg["n_datapoints"] = 2000
        expr.cfg["method"] = "label_group_names"
        expr.cfg["label_method"] = "group_names"
        expr.cfg["eval_label"] = "evaluate_group_names"
        expr.cfg["out_file"] = make_out_label(expr.cfg)
        expr.run_label()