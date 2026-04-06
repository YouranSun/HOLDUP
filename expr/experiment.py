import pandas as pd
import numpy as np

from utils.evaluate import micro_precision_recall, macro_precision_recall, pairwise_precision_recall, cluster_majority_accuracy
from utils.utils import sample_small_set

from models.lm import LM
from models.litellm_rm import LiteLLMRM
from models.types import LMStats

from expr.clustering_factory import get_clustering

from configs.example_datasets import DATASETS
from configs.tasks import TASKS

import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

class Experiment:
    def __init__(self, dataset_name: str, task_name: str, model_cheap: str, model_expensive: str):
        if dataset_name in DATASETS:
            self.cfg = DATASETS[dataset_name].copy()
        else:
            raise ValueError(f"Unknown dataset: {dataset_name}")
        
        self.cfg["dataset"] = dataset_name
        self.cfg["task"] = task_name
        self.load_task()

        self.API_KEY_CHEAP = os.environ.get("API_KEY_CHEAP")
        self.API_BASE_CHEAP = os.environ.get("API_BASE_CHEAP", None)
        self.API_VERSION_CHEAP = os.environ.get("API_VERSION_CHEAP", None)

        self.API_KEY_EXPENSIVE = os.environ.get("API_KEY_EXPENSIVE")
        self.API_BASE_EXPENSIVE = os.environ.get("API_BASE_EXPENSIVE", None)
        self.API_VERSION_EXPENSIVE = os.environ.get("API_VERSION_EXPENSIVE", None)

        self.lm = LM(
            model=model_cheap,
            api_key=self.API_KEY_CHEAP,
            api_base=self.API_BASE_CHEAP,
            api_version=self.API_VERSION_CHEAP)
        
        self.small_lm = LM(
            model=model_expensive,
            api_key=self.API_KEY_EXPENSIVE,
            api_base=self.API_BASE_EXPENSIVE,
            api_version=self.API_VERSION_EXPENSIVE)

        self.rm = LiteLLMRM(model="azure/text-embedding-3-large")

        self.models = [self.lm, self.small_lm]
        self.cfg["small_lm"] = self.small_lm

        self.df = None
        self.results = None

    def sample_and_clean(self, full_df, true_label_col, n_datapoints, rng):
        test_df = sample_small_set(
            full_df, true_label_col, n_datapoints, rng=rng
        ).reset_index(drop=True)
        return test_df

    def load_data(self):
        path = self.cfg["path"]
        ext = os.path.splitext(path)[1].lower()
        
        if ext == ".csv":
            df = pd.read_csv(path)
        elif ext == ".json":
            df = pd.read_json(path)
        else:
            raise ValueError(f"Unsupported file type: {ext}")

        if self.cfg.get("score_labels"):
            gt_names = self.cfg["gt_names"] = list(self.cfg["score_labels"].values())
            true_label_mapping = self.cfg["score_labels"]
            df[self.cfg["true_label_col"]] = df[self.cfg["true_label_col"]].apply(lambda x: gt_names.index(true_label_mapping[x]))
        else:
            if self.cfg.get("factorize"):
                gt_names = self.cfg["gt_names"]
                df[self.cfg["true_label_col"]] = df[self.cfg["true_label_col"]].apply(lambda x: gt_names.index(x))

        self.df = df
        self.cfg["n_clusters"] = df[self.cfg["true_label_col"]].nunique()

    def load_task(self):
        task_name = self.cfg["task"]
        if task_name not in TASKS:
            raise ValueError(f"Unknown task: {task_name}")
        self.cfg.update(TASKS[task_name])

    def run(self):
        self.load_data()
        self.results, self.stats = self.run_multiple_experiments(full_df=self.df, model=self.lm, **self.cfg)

    def run_multiple_experiments(self, full_df: pd.DataFrame, model, **cfg):
        if cfg.get("n_datapoints") is None:
            cfg["n_datapoints"] = len(full_df)
        _cluster = get_clustering(cfg.get("method"))

        true_label_col = cfg["true_label_col"]
        cluster_col = cfg["cluster_col"]

        n_sample_sets = cfg.get("n_sample_sets", 5)
        repeats_per_set = cfg.get("repeats_per_set", 1)
        n_datapoints = cfg.get("n_datapoints", 100)
        rng = cfg.get("rng", np.random.default_rng(42))

        all_metrics = []
        all_stats = []

        for set_idx in range(n_sample_sets):
            test_df = self.sample_and_clean(full_df, true_label_col, n_datapoints, rng)

            for rep in range(repeats_per_set):
                run_cfg = cfg.copy()
                self.lm.reset_stats()
                self.rm.total_cost = 0

                labels = _cluster(test_df, model, **run_cfg)

                result_df = pd.DataFrame({
                    "groundtruth": test_df[true_label_col].tolist(),
                    "output_clusters": labels
                })

                macro_prec, macro_rec, macro_f1 = macro_precision_recall(result_df, "groundtruth", "output_clusters")
                micro_prec, micro_rec, micro_f1 = micro_precision_recall(result_df, "groundtruth", "output_clusters")
                pairw_prec, pairw_rec, pairw_f1 = pairwise_precision_recall(result_df, "groundtruth", "output_clusters")
                acc = cluster_majority_accuracy(result_df, "groundtruth", "output_clusters")

                metrics = {
                    "macro_p": macro_prec, "macro_r": macro_rec, "macro_f1": macro_f1,
                    "micro_p": micro_prec, "micro_r": micro_rec, "micro_f1": micro_f1,
                    "pairw_p": pairw_prec, "pairw_r": pairw_rec, "pairw_f1": pairw_f1,
                    "acc": acc,
                    "embedding": self.rm.total_cost
                }

                all_metrics.append(metrics)
                merged_stats = {}

                total_usage = LMStats.TotalUsage()

                for enum_model in self.models:
                    enum_model.snapshot_stats()
                    total_usage += sum(
                        [usage[0] for usage in enum_model.stats.recorded_usage.values()],
                        LMStats.TotalUsage())
                    merged_stats.update({
                        k: v[0] 
                        for k, v in enum_model.stats.recorded_usage.items()
                    })
                merged_stats["TOTAL"] = total_usage

                print(f"[Accuracy] A={metrics['acc']:.4f}  A_clu={metrics['micro_f1']:.4f} A_scr={metrics['pairw_f1']:.4f}")
                print(f"[Cost] {merged_stats['TOTAL']}")
                all_stats.append(merged_stats)

        return all_metrics, all_stats