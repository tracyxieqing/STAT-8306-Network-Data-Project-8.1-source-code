"""Shared concept-matching vocabulary for the Course & Job Knowledge Map.

Maps each concept node ID (see data/nodes_concepts.csv) to a list of
lowercase phrases. A phrase matches on word boundaries, so short terms
like "git" or "api" do not fire inside longer words ("digit", "rapid").

Used by:
  - build_course_graph.py  -> course --teaches--> concept edges
  - build_postings.py      -> posting --requires--> concept edges
"""

import re

CONCEPT_PATTERNS = {
    # --- data structures & algorithms ---
    "concept:complexity_analysis": ["complexity analysis", "time complexity",
        "big-o", "asymptotic", "np-complete", "np-completeness"],
    "concept:arrays_strings": ["arrays", "string manipulation", "two pointer",
        "two-pointer"],
    "concept:hash_tables": ["hash table", "hashing", "hash map", "hashmap",
        "dictionaries", "symbol table"],
    "concept:linked_lists": ["linked list"],
    "concept:stacks_queues": ["stacks and queues", "stack and queue",
        "stacks, queues"],
    "concept:recursion": ["recursion", "recursive"],
    "concept:sorting_searching": ["sorting", "binary search", "bubble sort",
        "insertion sort", "selection sort", "sequential search"],
    "concept:binary_trees_bst": ["binary tree", "binary search tree",
        "balanced tree", "tree traversal", "trees and graphs"],
    "concept:heaps_priority_queues": ["heap", "priority queue"],
    "concept:graph_traversal": ["graph traversal", "breadth-first",
        "depth-first", "bfs", "dfs", "graph algorithm"],
    "concept:shortest_paths": ["shortest path", "dijkstra", "bellman-ford"],
    "concept:greedy_algorithms": ["greedy"],
    "concept:backtracking": ["backtracking"],
    "concept:dynamic_programming": ["dynamic programming", "memoization"],
    # --- math & statistics ---
    "concept:linear_algebra": ["linear algebra", "matrix", "matrices",
        "eigenvalue", "eigendecomposition"],
    "concept:calculus_optimization": ["calculus", "derivatives", "convexity"],
    "concept:probability_theory": ["probability", "random variable",
        "conditional expectation", "discrete probability"],
    "concept:statistical_distributions": ["distributions", "normal distribution",
        "poisson", "binomial"],
    "concept:hypothesis_testing": ["hypothesis test", "hypothesis testing",
        "p-value", "confidence interval", "statistical test",
        "statistical significance", "statistical analysis",
        "statistical modeling", "statistical modelling"],
    "concept:linear_regression": ["linear regression", "least squares",
        "regression analysis", "regression model", "regression",
        "predictive modeling", "predictive modelling"],
    "concept:logistic_regression": ["logistic regression",
        "generalized linear model"],
    "concept:bayesian_inference": ["bayesian"],
    "concept:time_series_analysis": ["time series", "arima", "forecasting",
        "stationarity"],
    "concept:ab_testing": ["a/b test", "ab test", "a/b testing",
        "experimental design", "randomized experiment", "experimentation"],
    "concept:monte_carlo_simulation": ["monte carlo", "stochastic simulation"],
    "concept:numerical_optimization": ["numerical optimization",
        "gradient descent", "convex optimization", "linear programming",
        "mathematical optimization"],
    "concept:stochastic_processes": ["stochastic process", "markov",
        "brownian", "martingale"],
    "concept:causal_inference": ["causal", "difference-in-differences",
        "instrumental variable", "uplift"],
    # --- machine learning ---
    "concept:supervised_learning": ["supervised learning", "machine learning",
        "classification and regression", "data mining",
        "statistical learning", "predictive analysis"],
    "concept:model_evaluation": ["model evaluation", "cross-validation",
        "cross validation", "overfitting", "model selection", "bias-variance"],
    "concept:feature_engineering": ["feature engineering", "feature selection",
        "feature extraction"],
    "concept:tree_ensembles": ["random forest", "xgboost", "gradient boosting",
        "decision tree", "ensemble method", "boosting"],
    "concept:clustering": ["clustering", "k-means", "kmeans",
        "unsupervised learning", "spectral clustering"],
    "concept:dimensionality_reduction": ["dimensionality reduction",
        "principal component", "pca", "t-sne", "umap"],
    "concept:neural_networks": ["neural network", "deep learning",
        "backpropagation", "perceptron", "pytorch", "tensorflow"],
    "concept:cnn": ["convolutional", "cnn", "computer vision",
        "image recognition", "image processing"],
    "concept:sequence_models_transformers": ["transformer", "recurrent",
        "lstm", "attention mechanism", "sequence model", "bert"],
    "concept:nlp": ["natural language processing", "nlp", "text mining",
        "machine translation", "named entity", "sentiment",
        "language model"],
    "concept:llm_applications": ["llm", "large language model", "prompt",
        "retrieval-augmented", "rag", "fine-tuning", "generative ai",
        "genai", "chatgpt"],
    "concept:recommender_systems": ["recommender", "recommendation system",
        "collaborative filtering"],
    "concept:graph_neural_networks": ["graph neural", "graph convolutional",
        "gcn", "graphsage", "node classification", "link prediction",
        "knowledge graph"],
    "concept:reinforcement_learning": ["reinforcement learning", "q-learning",
        "policy gradient", "markov decision"],
    "concept:mlops_deployment": ["mlops", "model deployment", "model serving",
        "model monitoring", "ml pipeline", "machine learning pipeline"],
    "concept:network_analysis": ["network analysis", "social network",
        "centrality", "community detection", "network data",
        "graph theory", "network science", "network measures"],
    # --- data & systems ---
    "concept:sql_querying": ["sql", "mysql", "postgresql", "bigquery",
        "query language"],
    "concept:data_cleaning_wrangling": ["data cleaning", "data cleansing",
        "data wrangling", "data preparation", "data manipulation",
        "data preprocessing", "pre-processing", "pandas", "data analysis"],
    "concept:data_visualization": ["visualization", "visualisation", "tableau",
        "power bi", "powerbi", "power-bi", "looker", "dashboard", "matplotlib",
        "data storytelling", "google analytics"],
    "concept:git_version_control": ["git", "github", "gitlab",
        "version control"],
    "concept:relational_db_design": ["database design", "normalization",
        "entity-relationship", "relational model", "relational database",
        "database management", "indexing", "relational algebra",
        "data modeling", "data modelling", "oracle", "sql server"],
    "concept:nosql_databases": ["nosql", "mongodb", "cassandra", "dynamodb",
        "redis", "key-value store"],
    "concept:etl_data_pipelines": ["etl", "data pipeline", "airflow",
        "data integration", "data warehouse", "warehousing", "snowflake",
        "redshift", "hive", "dbt", "data engineering"],
    "concept:cloud_platforms": ["aws", "azure", "gcp", "google cloud",
        "amazon web services", "cloud computing", "cloud platform",
        "cloud services", "s3", "ec2", "lambda"],
    "concept:api_development": ["api", "rest", "restful", "graphql",
        "microservice", "web service"],
    "concept:distributed_computing_spark": ["spark", "pyspark", "hadoop",
        "mapreduce", "map-reduce", "distributed computing",
        "distributed system", "parallel computing", "big data", "databricks"],
    "concept:streaming_data": ["kafka", "flink", "stream processing",
        "streaming", "real-time data"],
    "concept:docker_kubernetes": ["docker", "kubernetes", "container",
        "containerization"],
    "concept:system_design": ["system design", "scalability", "load balancing",
        "caching", "software architecture"],
    # --- computer science core (matches the CDS syllabus vocabulary) ---
    "concept:object_oriented_programming": ["object-oriented",
        "object oriented", "oop", "inheritance", "polymorphism",
        "design pattern", "abstract data type"],
    "concept:web_development": ["web development", "web programming",
        "world wide web", "web application", "web technolog"],
    "concept:discrete_mathematics": ["discrete mathematics",
        "discrete structures", "set theory", "combinatorics",
        "counting techniques", "mathematical reasoning",
        "propositional logic", "mathematical logic"],
    "concept:operating_systems": ["operating system", "cpu scheduling",
        "process synchronization", "memory management", "file system",
        "deadlock"],
    "concept:computer_architecture": ["computer architecture",
        "computer organization", "assembly language", "instruction set",
        "pipelining", "logic design"],
    "concept:computer_networks": ["computer network",
        "communication network", "network protocol", "tcp/ip", "routing",
        "congestion control", "network structure"],
    "concept:software_engineering_practices": ["software engineering",
        "requirements engineering", "software design", "software process",
        "software testing", "software development lifecycle"],
    "concept:mobile_development": ["mobile app", "mobile application",
        "android", "ios development"],
    "concept:computer_graphics": ["computer graphics", "rendering",
        "shading", "computer animation", "image synthesis"],
    "concept:game_development": ["game design", "game development",
        "game engine", "computer game", "game programming"],
    "concept:cybersecurity": ["cyber security", "cybersecurity",
        "network security", "information security", "penetration test",
        "ethical hacking", "malware", "intrusion detection",
        "digital forensics", "cyber attack", "data privacy",
        "access control", "authentication"],
    "concept:blockchain_fintech": ["blockchain", "smart contract",
        "cryptocurrency", "fintech", "financial technology", "web3",
        "electronic payment", "electronic commerce", "e-commerce",
        "decentralized"],
    "concept:compilers": ["compiler", "compiling", "lexical analysis",
        "parsing techniques", "code generation"],
    "concept:cryptography": ["cryptography", "cryptographic", "encryption",
        "public key", "digital signature", "quantum key"],
    "concept:robotics": ["robotics", "robot", "kinematics",
        "motion planning"],
    "concept:quantum_computing": ["quantum computing", "quantum information",
        "quantum algorithm", "qubit", "quantum theory", "quantum system"],
    "concept:bioinformatics": ["bioinformatics", "genomic", "omics",
        "sequence alignment", "biostatistics", "biomedical",
        "clinical trial", "medical image"],
}

# Tool/language skills form a separate node layer (skill:*): postings demand
# them and courses teach them, but they are not "concepts" in the syllabus
# sense. Kept apart so the concept classification labels stay clean.
SKILL_PATTERNS = {
    "skill:python": ["python"],
    "skill:r": ["r"],
    "skill:java": ["java"],
    "skill:scala": ["scala"],
    "skill:cpp": ["c++", "cpp"],
    "skill:csharp": ["c#"],
    "skill:javascript": ["javascript", "node.js", "nodejs", "react",
        "typescript"],
    "skill:golang": ["golang"],  # bare "go" is a common English word
    "skill:excel": ["excel", "spreadsheet"],
    "skill:powerpoint": ["powerpoint"],
    "skill:sas": ["sas"],
    "skill:spss": ["spss"],
    "skill:stata": ["stata"],
    "skill:matlab": ["matlab"],
    "skill:numpy": ["numpy"],
    "skill:scikit_learn": ["scikit-learn", "scikit learn", "sklearn"],
    "skill:linux": ["linux", "unix", "shell script", "bash"],
    "skill:jira_agile": ["jira", "agile", "scrum"],
    "skill:ci_cd": ["ci/cd", "continuous integration", "jenkins"],
    "skill:haskell": ["haskell", "functional programming"],
}


def _compile(patterns):
    """One regex per node.

    - \\b keeps short terms from matching inside longer words ("digit",
      "rapid"), but is only applied next to word characters: phrases ending
      in symbols ("c#", "c++") would otherwise never match, because \\b
      needs a word char on one side.
    - an optional (e?s) tail accepts plain plurals ("llms", "dashboards",
      "data pipelines"); skipped for very short terms so "r" stays exact.
    """
    compiled = {}
    for nid, phrases in patterns.items():
        parts = []
        for p in phrases:
            rx = re.escape(p)
            if p[0].isalnum():
                rx = r"\b" + rx
            if p[-1].isalnum():
                rx += (r"(?:e?s)?\b" if len(p) >= 3 else r"\b")
            parts.append(rx)
        compiled[nid] = re.compile("(?:" + "|".join(parts) + ")",
                                   re.IGNORECASE)
    return compiled


_CONCEPTS = _compile(CONCEPT_PATTERNS)
_SKILLS = _compile(SKILL_PATTERNS)


def match_concepts(text):
    """Return the set of concept IDs whose vocabulary appears in `text`."""
    if not text:
        return set()
    return {cid for cid, rx in _CONCEPTS.items() if rx.search(text)}


def match_skills(text):
    """Return the set of skill IDs whose vocabulary appears in `text`."""
    if not text:
        return set()
    return {sid for sid, rx in _SKILLS.items() if rx.search(text)}
