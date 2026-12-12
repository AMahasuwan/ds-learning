# ds_learning syllabus (approved course map)

About 32 weeks at 6-8 h/week, 2 modules per week. 52 numbered modules (m01-m52) plus the m00 plumbing demo.
The approved map said "about 55"; numbering the listed topics sequentially, with the capstone split into 7 parts, gives 52.
Spare weeks absorb the heavier Deep Learning modules.

Folder rule: `modules/<block folder>/<module id>/`, e.g. `modules/b1_linear/m07_linear_regression/`.
Module ids are also listed in `dslearn/course_map.py` (used by the Streamlit app); keep both in sync.
Every model module follows `course/module_template.md` (8 parts); Block 0 uses the lighter foundation variant.

## Block 0: Foundations (weeks 1-4) - folder `b0_foundations`

| Module | Topic | Week |
|---|---|---|
| m01_linear_algebra | Linear algebra | 1 |
| m02_calculus_gradients | Calculus & gradients | 1 |
| m03_probability | Probability | 2 |
| m04_statistics_estimation | Statistics: likelihood & estimation | 2 |
| m05_optimisation_gradient_descent | Optimisation & gradient descent | 3-4 |
| m06_information_theory | Information theory (entropy, cross-entropy, KL) | 3-4 |

## Block 1: Linear & probabilistic (weeks 5-9) - folder `b1_linear`

| Module | Topic | Week |
|---|---|---|
| m07_linear_regression | Linear regression | 5 |
| m08_ridge_lasso_elastic_net | Ridge / lasso / elastic net | 5 |
| m09_logistic_regression | Logistic regression | 6 |
| m10_glms | Generalised linear models (GLMs) | 6-7 |
| m11_naive_bayes | Naive Bayes | 7 |
| m12_lda_qda | LDA / QDA | 8 |
| m13_knn | k-nearest neighbours (kNN) | 8-9 |

## Block 2: Kernels & trees (weeks 10-13) - folder `b2_kernels_trees`

| Module | Topic | Week |
|---|---|---|
| m14_svm_kernels | SVM & kernels | 10 |
| m15_decision_trees | Decision trees | 11 |
| m16_random_forest | Random forest | 12 |
| m17_gradient_boosting | Gradient boosting (XGBoost / LightGBM / CatBoost) | 12-13 |

## Block 3: Unsupervised (weeks 14-17) - folder `b3_unsupervised`

| Module | Topic | Week |
|---|---|---|
| m18_kmeans | k-means | 14 |
| m19_gmm_em | Gaussian mixtures & EM | 14 |
| m20_hierarchical_clustering | Hierarchical clustering | 15 |
| m21_dbscan | DBSCAN | 15 |
| m22_pca | PCA | 16 |
| m23_ica | ICA | 16 |
| m24_tsne_umap | t-SNE / UMAP | 17 |
| m25_anomaly_detection | Anomaly detection (isolation forest, LOF, one-class SVM) | 17 |

## Block 4: Bayesian & time series (weeks 18-20) - folder `b4_bayesian_timeseries`

| Module | Topic | Week |
|---|---|---|
| m26_bayesian_mcmc | Bayesian inference & MCMC | 18 |
| m27_gaussian_processes | Gaussian processes | 18-19 |
| m28_arima | ARIMA | 19 |
| m29_kalman_filter | Kalman filter | 20 |
| m30_hmm | Hidden Markov models | 20 |

## Block 5: Deep learning (TensorFlow/Keras) (weeks 21-28) - folder `b5_deep_learning`

| Module | Topic | Week |
|---|---|---|
| m31_mlp_backprop | MLP + backprop from scratch | 21 |
| m32_training_techniques | Training techniques (init, Adam, dropout, batchnorm) | 21-22 |
| m33_cnn | Convolutional networks (CNN) | 22-23 |
| m34_rnn_lstm_gru | RNN / LSTM / GRU | 23-24 |
| m35_attention_transformers | Attention & Transformers | 24-25 |
| m36_autoencoders_vae | Autoencoders / VAE | 25-26 |
| m37_gan | GANs | 26 |
| m38_diffusion_basics | Diffusion basics | 27 |
| m39_gnn | Graph neural networks (GNN) | 27-28 |
| m40_tabular_dl | Deep learning for tabular data | 28 |

## Block 6: Trustworthy models (weeks 29-30) - folder `b6_trustworthy`

| Module | Topic | Week |
|---|---|---|
| m41_validation_leakage | Validation & leakage | 29 |
| m42_imbalance | Class imbalance | 29 |
| m43_explainability_shap | Explainability (SHAP) | 29-30 |
| m44_uncertainty | Uncertainty | 30 |
| m45_model_selection | Model selection | 30 |

## Block 7: Capstones (weeks 31-32) - folder `b7_capstones`

| Module | Topic | Week |
|---|---|---|
| m46_capstone_problem_data | Capstone: problem framing & test data | 31 |
| m47_capstone_linear_probabilistic | Capstone: linear & probabilistic models | 31 |
| m48_capstone_trees_boosting | Capstone: trees & boosting | 31 |
| m49_capstone_kernels_neighbours | Capstone: SVM & kNN | 31-32 |
| m50_capstone_unsupervised_anomaly | Capstone: unsupervised / anomaly view | 32 |
| m51_capstone_deep_learning | Capstone: deep learning model | 32 |
| m52_capstone_comparison_report | Capstone: compare 5+ families & report | 32 |

## Block 7 capstone brief

One electronics test-data problem (synthetic, seeded, generated in `dslearn/data.py`) solved with 5+ model families from Blocks 1-5, compared on the same validation scheme from Block 6.
