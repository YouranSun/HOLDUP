from expr.experiment import Experiment

from expr.Cascade import cascade_budget
from expr.Pairwise import pairwise
from expr.cluster_names import cluster_by_names_groundtruth_cluster_extend
from expr.Scoring import scoring_extend
from expr.Clustering import pairwise_gen_labels_extend

from dotenv import load_dotenv
load_dotenv()

def holdup(dataset_name: str, task_name: str, model_1: str, model_2: str, budget: float):
    expr = Experiment(dataset_name=dataset_name, task_name=task_name, model_1=model_1, model_2=model_2)
    expr.cfg["n_sample_sets"] = 1
    expr.cfg["budget"] = budget

    expr.run()


holdup(dataset_name="ag_news_classification", task_name="classification", model_1="azure/gpt-4.1", model_2="azure/gpt-4.1-nano", budget = 0.5)
# holdup(dataset_name="ag_news_clustering", task_name="clustering", model_1="azure/gpt-4.1", model_2="azure/gpt-4.1-nano", budget = float('inf'))
# holdup(dataset_name="yelp", task_name="scoring", model_1="azure/gpt-4.1", model_2="azure/gpt-4.1-nano", budget = float('inf'))