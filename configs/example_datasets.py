DATASETS = {
    "Ag_News_classification": {
        "path": "examples/ag-news.csv",
        "true_label_col": "Class",
        "gt_names": ["World", "Sports", "Business", "Science and Technology"],
        "cluster_col": "Description",
        "hint": "Classify news articles by topic.",
        "factorize": "Class",
    },
    "Ag_News_clustering": {
        "path": "examples/ag-news.csv",
        "gt_names": ["World", "Sports", "Business", "Science and Technology"],
        "true_label_col": "Class",
        "cluster_col": "Description",
        "hint": "Cluster news articles by topic.",
        "factorize": "Class",
    },
    "Yelp": {
        "true_label_col": "class_index",
        "score_labels": {1: "Very negative", 2: "Negative", 3: "Neutral", 4: "Positive", 5: "Very positive"},
        "cluster_col": "review_text",
        "gt_names": ["Very negative", "Negative", "Neutral", "Positive", "Very positive"],
        "hint": "Cluster the comments by their sentiment, from 1 (Very Negative) to 5 (Very Positive).",
        "scoring_goal": "Which group of the comments has a more positive sentiment? Output 0 if group A has more positive sentiment, 1 if group B has more positie sentiment.",
    },
}

OTHER_DATASETS = {
    # Classification and clustering datasets
    "Blurb": {
        "true_label_col": "d1",
        "cluster_col": "body",
        "gt_names": [
            'Mystery & Suspense', 'Reference', 'Children’s Middle Grade Books', 'Romance', 'Religion & Philosophy',
            'History', 'Self-Improvement', 'Fantasy', 'Cooking', 'Popular Science',
            'Women’s Fiction', 'Historical Fiction', 'Paranormal Fiction', 'Spiritual Fiction', 'Arts & Entertainment',
            'Science Fiction', 'Health & Fitness', 'Business', 'Fiction Classics', 'Sports',
            'Biography & Memoir', 'Military Fiction', 'Crafts, Home & Garden', 'Travel', 'Gothic & Horror',
            'Psychology', 'Literary Criticism', 'Literary Fiction', 'Pets', 'Politics',
            'Western Fiction', 'Literary Collections', 'Graphic Novels & Manga', 'Nonfiction Classics', 'Games',
            'Parenting'
        ],
        "hint": "Classify the books dataset by genre of books.",
        "factorize": True,
    },
    "Mtop": {
        "true_label_col": "intent",
        "cluster_col": "content",
        "gt_names": ['event', 'weather', 'alarm', 'reminder', 'recipes', 'calling', 'news', 'timer', 'messaging', 'people', 'music'],
        "hint": "Classify the dialog by the intent (actions the person wishes to take) based on what they say.",
        "factorize": True,
    },
    "Massive": {
        "true_label_col": "scenario",
        "cluster_col": "utt",
        "gt_names": [
            'alarm', 'audio', 'iot', 'calendar', 'play',
            'general', 'datetime', 'takeaway', 'news', 'music',
            'weather', 'qa', 'social', 'recommendation', 'cooking',
            'transport', 'email', 'lists'
        ],
        "hint": "Classify the dialog by the intent (actions the person wishes to take) based on what they say.",
        "factorize": True,
    },
    "Clinc": {
        "true_label_col": "domain",
        "cluster_col": "content",
        "gt_names": ['travel', 'banking', 'utility', 'small_talk', 'work', 'credit_cards', 'meta', 'home', 'auto_and_commute', 'kitchen_and_dining'],
        "hint": "Classify the user's dialog by the intent (actions the user wishes to take) based on their query.",
        "factorize": True,
    },
    "DBPedia": {
        "true_label_col": "label",
        "cluster_col": "content",
        "gt_names": ["Company", "Educational Instituion", "Artist", "Athelete", "Office Holder", "Mean of Transporation", "Building", "Natural Place", "Village", "Animal", "Plant", "Album", "Film", "Writtem Work"],
        "hint": "Classify the wikipedia entries by the top-level class.",
    },
    "Goemo": {
        "true_label_col": "emotion",
        "cluster_col": "text",
        "gt_names": [
            'admiration','amusement','anger','annoyance','approval','caring','confusion',
            'curiosity','desire','disappointment','disapproval','disgust','embarrassment',
            'excitement','fear','gratitude','grief','joy','love','nervousness','optimism',
            'pride','realization','relief','remorse','sadness','surprise','neutral'
        ],
        "hint": "Classify the texts by the user's emotion.",
        "factorize": True,
    },
    "Arxiv": {
        "true_label_col": "parent_field_full",
        "cluster_col": "title",
        "gt_names": ["Astrophysics", "Condensed Matter", "General Relativity and Quantum Cosmology", "High Energy Physics - Experiment", "High Energy Physics - Lattice",
            "High Energy Physics - Phenomenology", "High Energy Physics - Theory", "Mathematical Physics", "Nonlinear Sciences", "Nuclear Experiment",
            "Nuclear Theory", "Physics", "Quantum Physics", "Mathematics", "Computer Science",
            "Quantitative Biology", "Quantitative Finance", "Statistics", "Electrical Engineering and Systems Science", "Economics",
            "Chemical Physics", "Algebraic Geometry", "Atmospheric and Oceanic Sciences", "Chaotic Dynamics", "Computation and Language",
            "Differential Geometry", "Functional Analysis", "Pattern Formation and Solitons", "Exactly Solvable and Integrable Systems", "Superconductivity",
            "Accelerator Physics", "Adaptation and Self-Organizing Systems", "Bayesian Analysis", "Cellular Automata and Lattice Gases", "Materials Theory",
            "Plasma Physics", "Atomic Physics", "Quantum Algebra"
        ],
        "hint": "Classify the paper titles by the parent fields on arxiv.",
        "factorize": True,
    },
    'BioRxiv': {
        "true_label_col": "category",
        "cluster_col": "title",
        "gt_names": ['neuroscience', 'genetics', 'genomics', 'plant biology', 'ecology', 
            'bioinformatics', 'immunology', 'cancer biology', 'biophysics', 'pharmacology and toxicology',
            'bioengineering', 'evolutionary biology', 'microbiology', 'developmental biology', 'systems biology',
            'molecular biology', 'physiology', 'cell biology', 'animal behavior and cognition', 'biochemistry',
            'zoology', 'synthetic biology', 'pathology', 'scientific communication and education', 'paleontology'],
        "hint": "Classify the paper titles by categories on bioRxiv.",
        "factorize": True,
    },
    'MedRxiv': {
        "true_label_col": "category",
        "cluster_col": "title",
        "gt_names": [
            'genetic and genomic medicine', 'health informatics', 'epidemiology', 'psychiatry and clinical psychology', 'neurology',
            'nursing', 'occupational and environmental health', 'infectious diseases', 'intensive care and critical care medicine', 'cardiovascular medicine',
            'public and global health', 'transplantation', 'obstetrics and gynecology', 'oncology', 'endocrinology',
            'health systems and quality improvement', 'radiology and imaging', 'nutrition', 'health economics', 'pathology',
            'pediatrics', 'primary care research', 'rehabilitation medicine and physical therapy', 'respiratory medicine', 'sports medicine',
            'surgery', 'medical ethics', 'forensic medicine', 'gastroenterology', 'pain medicine',
            'medical education', 'nephrology', 'allergy and immunology', 'hiv aids', 'palliative medicine',
            'orthopedics', 'geriatric medicine', 'health policy', 'pharmacology and therapeutics', 'toxicology',
            'ophthalmology', 'dermatology', 'emergency medicine', 'rheumatology', 'addiction medicine',
            'otolaryngology', 'sexual and reproductive health', 'hematology', 'urology', 'dentistry and oral medicine',
            'anesthesia'
        ],
        "hint": "Classify the paper titles by categories on bioRxiv.",
        "factorize": True,
    },


    # Scoring datasets
    "Amazon": {
        "true_label_col": "rating",
        "score_labels": {1: "Very Negative", 2: "Negative", 3: "Neutral", 4: "Positive", 5: "Very Positive"},
        "cluster_col": "text",
        "hint": "Score the Amazon ratings, from 1 (Very Negative) to 5 (Very Positive)",
        "scoring_goal": "Which group of Amazon ratings are more positive? Output 0 if Group A is more postive and 1 if Group B is more positive.",
    },
    "Asap": {
        "true_label_col": "score1",
        "score_labels": {1: "Not Persuasive", 2: "Minimally Persuasive", 3: "Slightly Persuasive", 4: "Moderately Persuasive", 5: "Very Persuasive", 6: "Extremely Persuasive"},
        "cluster_col": "essay",
        "hint": "Score the student written essays based on their persuasiveness, from 1 (Not Persuasive) to 5 (Very Persuasive).",
        "scoring_goal": "Which group of student written essays are more persuasive? Output 0 if Group A is more persuasive, and 1 if Group B is more persupasive.",
    },
    "Sentiment": {
        "true_label_col": "label",
        "score_labels": {1: "Negative", 2: "Neutral", 3: "Positive"},
        "gt_names": ["Negative", "Neutral", "Positive"],
        "cluster_col": "tweet_text",
        "hint": "Score the tweets by sentiment about COVID-19 vaccination.",
        "scoring_goal": "Compare and output the tweet with a more positive sentiment.",
    },
    "Ticket_Support": {
        "true_label_col": "priority_score",
        "score_labels": {1: "Low", 2: "Medium", 3: "High", 4: "Critical"},
        "gt_names": ["Low", "Medium", "High", "Critical"],
        "cluster_col": "ticket_description",
        "index_name": "ticket_index",
        "hint": "Score the customer support tickets that should be prioritized similarly.",
        "scoring_goal": "Which group of customer support tickets has a higher priority? Output 0 if group A has a higher priority, 1 if group B has a higher priority.",
    },
}