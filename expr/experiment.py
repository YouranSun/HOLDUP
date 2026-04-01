import pandas as pd
import numpy as np
import random

from lotus.settings import settings
from evaluate import summarize, micro_precision_recall, macro_precision_recall, pairwise_precision_recall, cluster_majority_accuracy
from lotus.models import LM, SentenceTransformersRM, AzureOpenAIEmbeddingRM, LiteLLMRM
from lotus.vector_store import FaissVS
from lotus.types import LMStats

from utils import sample_small_set

from expr.clustering_factory import get_clustering
from evaluation.evaluation_factory import get_evaluation
from evaluation.evaluate_group_names import evaluate_group_names

from expr.statistics import write_wrong_pairs

from expr.datasets import DATASETS, SCORING

import statistics

import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

class Experiment:
    def __init__(self, dataset_name: str, **kwargs):
        if dataset_name in DATASETS:
            self.cfg = DATASETS[dataset_name].copy()
        elif dataset_name in SCORING:
            self.cfg = SCORING[dataset_name].copy()
        else:
            raise ValueError(f"Unknown dataset: {dataset_name}")
        
        np.set_printoptions(threshold=np.inf, linewidth=1000)
        self.cfg["dataset"] = dataset_name

        self.AZURE_API_KEY = kwargs.pop("AZURE_API_KEY", os.environ.get("AZURE_API_KEY"))
        self.AZURE_API_BASE = kwargs.pop("AZURE_API_BASE", os.environ.get("AZURE_API_BASE"))
        self.AZURE_API_VERSION = kwargs.pop("AZURE_API_VERSION", os.environ.get("AZURE_API_VERSION"))

        self.lm = LM(# model="azure/gpt-4o",
                    model="azure/gpt-4.1",
                     api_key=self.AZURE_API_KEY,
                     api_base=self.AZURE_API_BASE,
                     api_version=self.AZURE_API_VERSION)
        self.small_lm = LM(# model="azure/gpt-4o",
                    model=kwargs["small_lm"],
                     api_key=self.AZURE_API_KEY,
                     api_base=self.AZURE_API_BASE,
                     api_version=self.AZURE_API_VERSION)
        self.models = [self.lm, self.small_lm]
        # self.rm = SentenceTransformersRM(model="intfloat/e5-base-v2")
        self.rm = LiteLLMRM(model="azure/text-embedding-3-large")
        self.vs = FaissVS()
        settings.configure(lm=self.lm, rm=self.rm, vs=self.vs)

        # 用 kwargs 覆盖数据集默认参数
        for k, v in kwargs.items():
            self.cfg[k] = v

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

        if self.cfg.get("filter"):
            df = self.cfg["filter"](df)
        if self.cfg.get("true_label_mapping"):
            gt_names = self.cfg["gt_names"]
            true_label_mapping = self.cfg["true_label_mapping"]
            df[self.cfg["true_label_col"]] = df[self.cfg["factorize"]].apply(lambda x: gt_names.index(true_label_mapping[x]))
        elif self.cfg.get("factorize"):
            gt_names = self.cfg["gt_names"]
            # df[self.cfg["true_label_col"]], _ = pd.factorize(df[self.cfg["factorize"]])
            df[self.cfg["true_label_col"]] = df[self.cfg["factorize"]].apply(lambda x: gt_names.index(x))


        self.df = df
        self.cfg["n_clusters"] = df[self.cfg["true_label_col"]].nunique()
        self.cfg["small_lm"] = self.small_lm
        print("Size after filtering: ", len(df))
        print(df.head())
        print(self.cfg)

    def run(self):
        print("Before loading:", self.df)
        self.load_data()
        self.results, self.stats = self.run_multiple_experiments(full_df=self.df, model=self.lm, **self.cfg)
        self.summarize()

    def summarize(self):
        if self.results is None:
            raise RuntimeError("You need to run the experiment first!")

        summary_dict = {}
        # 收集 metrics
        for metric in ["macro_f1", "macro_p", "macro_r",
                    "micro_f1", "micro_p", "micro_r",
                    "pairw_f1", "pairw_p", "pairw_r", "acc", "embedding"]:
            mean, var, std = summarize(self.results, metric)
            summary_dict[metric] = {
                "mean": mean,
                "std": std,
                "var": var
            }

        steps = {step for stat in self.stats for step in stat}
        for metric in steps:
            mean = sum([stat[metric] for stat in self.stats], LMStats.TotalUsage()) / len(self.stats)
            summary_dict[metric] = {
                "mean": mean,
            }

        out_file = self.cfg["out_file"]
        with open(out_file, "w") as f:
            f.write("===== Overall Summary (mean ± std, variance) =====\n")
            for metric, vals in summary_dict.items():
                f.write(
                    f"{metric}: mean={vals.get('mean')}, std={vals.get('std')}, var={vals.get('val')}\n"
                )

        print(f"Summary written to {out_file}")

        self.summary = summary_dict
        return summary_dict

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

            print(f"\n===== Sample Set {set_idx+1}/{n_sample_sets} =====")
            print(f"test_df size={len(test_df)}")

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

                print(f"[Set {set_idx+1} | Repeat {rep+1}] "
                    f"Macro F1={metrics['macro_f1']:.4f}  Micro F1={metrics['micro_f1']:.4f}  "
                    f"Pairwise F1={metrics['pairw_f1']:.4f}  Acc={metrics['acc']:.4f}")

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
                all_stats.append(merged_stats)

        return all_metrics, all_stats

    
def make_out(cfg):
    return os.path.join("output", cfg["method"] + "-" + cfg["dataset"] + "-" + (str)(cfg["n_datapoints"]) + "-" + (str)(cfg.get("k", "")) + "-" + (str)(cfg.get("sim_threshold", "")) + ".out")

def make_out_label(cfg):
    return os.path.join("output", "label", cfg["label_method"], cfg["dataset"] + ".out")