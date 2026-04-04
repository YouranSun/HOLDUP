import os
import re

from configs.datasets import DATASETS, SCORING
from expr.experiment import Experiment, make_out
from utils.utils import best_batch_size

def extract_acc(text: str):
    acc_match = re.search(r'^acc:\s*mean=([0-9.]+)', text, re.MULTILINE)
    acc_mean = float(acc_match.group(1)) if acc_match else None
    return acc_mean

def extract_total_cost(text: str):
    total_match = re.search(r'^TOTAL:.*?total_cost=([0-9.]+)', text, re.MULTILINE)
    total_cost = float(total_match.group(1)) if total_match else None
    return total_cost

def extract_cas_cost(text: str):
    cas = re.findall(r'^cas-([0-9.]+)-([0-9.]+)[^:]+:.*?total_cost=([0-9.]+)', text, re.MULTILINE)
    print(cas)
    cas_point = int(cas[0][1]) if len(cas) else 0
    cas_cost = sum(float(x[2]) for x in cas)
    cas = re.findall(r'^cas[^:]+:.*?total_cost=([0-9.]+)', text, re.MULTILINE)
    cas_cost += sum(float(x) for x in cas)
    return cas_point, cas_cost

def extract_est_total_cost(text: str):
    est_costs = re.findall(r'^est-[^:]+:.*?total_cost=([0-9.]+)', text, re.MULTILINE)
    est_total_cost = sum(float(x) for x in est_costs)
    return est_total_cost

def extract_opt_total_cost(text: str):
    opt_costs = re.findall(r'^opt-[^:]+:.*?total_cost=([0-9.]+)', text, re.MULTILINE)
    opt_total_cost = sum(float(x) for x in opt_costs)
    return opt_total_cost

n_datapoints = 2000

def estimate(dataset, n_datapoints, content):

    acc_mean = extract_acc(content)
    total_cost = extract_total_cost(content)
    cas_point, cas_cost = extract_cas_cost(content)
    est_total_cost = extract_est_total_cost(content)
    opt_total_cost = extract_opt_total_cost(content)

    print(cas_cost, est_total_cost, opt_total_cost, total_cost)

    dataset_info = SCORING.get(dataset, None) if DATASETS.get(dataset, None) is None else DATASETS[dataset]

    batch_size = best_batch_size(None, len(dataset_info["gt_names"]))

    print(dataset)

    n = dataset_info["size"]

    expand_point = (n_datapoints - batch_size - cas_point)
    expand_point = (expand_point + batch_size - 1) // batch_size * batch_size
    expand_total_cost = total_cost - cas_cost - opt_total_cost - est_total_cost

    # c_pairwise * 200 + c_row * n + c_pairwise * r_filter * (n - 200)

    sel = (n_datapoints - batch_size - cas_point) / (n_datapoints - batch_size)

    estimated_cost1 = opt_total_cost + est_total_cost + cas_cost / (n_datapoints - batch_size) * (n - batch_size) + (opt_total_cost) / batch_size * sel * (n - batch_size)
    estimated_cost2 = opt_total_cost + est_total_cost + cas_cost / (n_datapoints - batch_size) * (n - batch_size) + ((expand_total_cost) / expand_point * sel * (n - batch_size) if expand_point else 0)

    # print(opt_total_cost, cas_total_cost, expand_total_cost)
    print("sel:", sel, "cas_point:", cas_point, "expand_point:", expand_point)
    print("cascade estimate:", (cas_cost) / (n_datapoints - batch_size) * (n - batch_size))
    print("expand estimate:", ((expand_total_cost) / expand_point * sel * (n - batch_size) if expand_point else 0))
    # print(opt_total_cost, batch_size, opt_total_cost / batch_size)
    # print(expand_total_cost, expand_point, expand_total_cost / expand_point)

    print("acc: {:.2f}".format(acc_mean))
    print("estimated_cost: {:.2f} {:.2f}".format(estimated_cost1, estimated_cost2))
    return acc_mean, estimated_cost2

if __name__ == "__main__":
    for dataset in [
        # 'ag_news',
        # 'arxiv_s2s_full_38',
        # 'bioRxiv_s2s_full_25',
        # 'blurb_d1',
        # 'clinc',
        # 'dbpedia_14',
        # 'goemo',
        # 'massive',
        # 'medRxiv_s2s_full_51',
        # 'mtop',
        'amazon'
    ]:
        cfg = {
            "method": "cascading_budget",
            "dataset": dataset,
            "n_datapoints": n_datapoints,
        }
        out = make_out(cfg)

        with open(out, "r") as f:
            content = f.read()

        acc, estimated_cost = estimate(dataset, n_datapoints, content)

        print(acc, estimated_cost)