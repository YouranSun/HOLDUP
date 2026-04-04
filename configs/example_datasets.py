DATASETS = {
    "ag_news_classification": {
        "path": "examples/ag-news.csv",
        "true_label_col": "Class",
        "gt_names": ["World", "Sports", "Business", "Science and Technology"],
        "cluster_col": "Description",
        "hint": "Cluster the news stories by the news sections.",
        "factorize": "Class",
    },
    "ag_news_clustering": {
        "path": "/mnt/data/youran/ag-news/ag-news.csv",
        "gt_names": ["World", "Sports", "Business", "Science and Technology"],
        "true_label_col": "Class",
        "cluster_col": "Description",
        "hint": "Cluster the news stories by the news sections.",
        "factorize": "Class",
    },
    "yelp": {
        "path": "/mnt/data/youran/yelp/test.csv",
        "true_label_col": "class_index",
        "cluster_col": "review_text",
        "score_labels": {1: "Very negative", 2: "Negative", 3: "Neutral", 4: "Positive", 5: "Very positive"},
        "gt_names": ["Very negative", "Negative", "Neutral", "Positive", "Very positive"],
        "hint": "Cluster the comments by their sentiment, from very negative to very positive.",
        "scoring_goal": "Compare the comments sentiment. Output 0 if group A has more positive sentiment, 1 if group B has more positie sentiment.",
        "factorize": "class_index",
        "min_score": 1,
        "max_score": 5
    },
}