"""Course map: single source of truth for module ids, titles, blocks and weeks.

Used by app/Home.py. Keep in sync with course/syllabus.md.
"""
BLOCKS = {
    0: {"folder": "b0_foundations", "title": "Foundations", "weeks": "1-4"},
    1: {"folder": "b1_linear", "title": "Linear & probabilistic", "weeks": "5-9"},
    2: {"folder": "b2_kernels_trees", "title": "Kernels & trees", "weeks": "10-13"},
    3: {"folder": "b3_unsupervised", "title": "Unsupervised", "weeks": "14-17"},
    4: {"folder": "b4_bayesian_timeseries", "title": "Bayesian & time series", "weeks": "18-20"},
    5: {"folder": "b5_deep_learning", "title": "Deep learning (TensorFlow/Keras)", "weeks": "21-28"},
    6: {"folder": "b6_trustworthy", "title": "Trustworthy models", "weeks": "29-30"},
    7: {"folder": "b7_capstones", "title": "Capstones", "weeks": "31-32"},
}

# (module_id, block, title, week)
MODULES = [
    ("m00_demo", 0, "Demo: plumbing check (grader, data, app)", "0"),
    ("m01_linear_algebra", 0, "Linear algebra", "1"),
    ("m02_calculus_gradients", 0, "Calculus & gradients", "1"),
    ("m03_probability", 0, "Probability", "2"),
    ("m04_statistics_estimation", 0, "Statistics: likelihood & estimation", "2"),
    ("m05_optimisation_gradient_descent", 0, "Optimisation & gradient descent", "3-4"),
    ("m06_information_theory", 0, "Information theory (entropy, cross-entropy, KL)", "3-4"),
    ("m07_linear_regression", 1, "Linear regression", "5"),
    ("m08_ridge_lasso_elastic_net", 1, "Ridge / lasso / elastic net", "5"),
    ("m09_logistic_regression", 1, "Logistic regression", "6"),
    ("m10_glms", 1, "Generalised linear models (GLMs)", "6-7"),
    ("m11_naive_bayes", 1, "Naive Bayes", "7"),
    ("m12_lda_qda", 1, "LDA / QDA", "8"),
    ("m13_knn", 1, "k-nearest neighbours (kNN)", "8-9"),
    ("m14_svm_kernels", 2, "SVM & kernels", "10"),
    ("m15_decision_trees", 2, "Decision trees", "11"),
    ("m16_random_forest", 2, "Random forest", "12"),
    ("m17_gradient_boosting", 2, "Gradient boosting (XGBoost / LightGBM / CatBoost)", "12-13"),
    ("m18_kmeans", 3, "k-means", "14"),
    ("m19_gmm_em", 3, "Gaussian mixtures & EM", "14"),
    ("m20_hierarchical_clustering", 3, "Hierarchical clustering", "15"),
    ("m21_dbscan", 3, "DBSCAN", "15"),
    ("m22_pca", 3, "PCA", "16"),
    ("m23_ica", 3, "ICA", "16"),
    ("m24_tsne_umap", 3, "t-SNE / UMAP", "17"),
    ("m25_anomaly_detection", 3, "Anomaly detection (isolation forest, LOF, one-class SVM)", "17"),
    ("m26_bayesian_mcmc", 4, "Bayesian inference & MCMC", "18"),
    ("m27_gaussian_processes", 4, "Gaussian processes", "18-19"),
    ("m28_arima", 4, "ARIMA", "19"),
    ("m29_kalman_filter", 4, "Kalman filter", "20"),
    ("m30_hmm", 4, "Hidden Markov models", "20"),
    ("m31_mlp_backprop", 5, "MLP + backprop from scratch", "21"),
    ("m32_training_techniques", 5, "Training techniques (init, Adam, dropout, batchnorm)", "21-22"),
    ("m33_cnn", 5, "Convolutional networks (CNN)", "22-23"),
    ("m34_rnn_lstm_gru", 5, "RNN / LSTM / GRU", "23-24"),
    ("m35_attention_transformers", 5, "Attention & Transformers", "24-25"),
    ("m36_autoencoders_vae", 5, "Autoencoders / VAE", "25-26"),
    ("m37_gan", 5, "GANs", "26"),
    ("m38_diffusion_basics", 5, "Diffusion basics", "27"),
    ("m39_gnn", 5, "Graph neural networks (GNN)", "27-28"),
    ("m40_tabular_dl", 5, "Deep learning for tabular data", "28"),
    ("m41_validation_leakage", 6, "Validation & leakage", "29"),
    ("m42_imbalance", 6, "Class imbalance", "29"),
    ("m43_explainability_shap", 6, "Explainability (SHAP)", "29-30"),
    ("m44_uncertainty", 6, "Uncertainty", "30"),
    ("m45_model_selection", 6, "Model selection", "30"),
    ("m46_capstone_problem_data", 7, "Capstone: problem framing & test data", "31"),
    ("m47_capstone_linear_probabilistic", 7, "Capstone: linear & probabilistic models", "31"),
    ("m48_capstone_trees_boosting", 7, "Capstone: trees & boosting", "31"),
    ("m49_capstone_kernels_neighbours", 7, "Capstone: SVM & kNN", "31-32"),
    ("m50_capstone_unsupervised_anomaly", 7, "Capstone: unsupervised / anomaly view", "32"),
    ("m51_capstone_deep_learning", 7, "Capstone: deep learning model", "32"),
    ("m52_capstone_comparison_report", 7, "Capstone: compare 5+ families & report", "32"),
]


def module_folder(module_id: str) -> str:
    """Repo-relative folder of a module, e.g. modules/b1_linear/m07_linear_regression."""
    if module_id == "m00_demo":
        return "modules/m00_demo"
    for mid, block, _title, _week in MODULES:
        if mid == module_id:
            return f"modules/{BLOCKS[block]['folder']}/{mid}"
    raise KeyError(module_id)
