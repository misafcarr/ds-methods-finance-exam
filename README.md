# Data Science Methods in Finance – Take-Home Exam (Dec 2025)

**Full presentation slides:** [ds_exam_presentation.pdf](ds_exam_presentation.pdf)

Full R solution to the take-home exam for *Data Science Methods in Finance* (Tilburg University, MSc Finance – Data Science Applications track), December 2025.

The task: predict a continuous target `y` from 45 predictors (`x1`–`x45`, a mix of numeric and categorical) using a sequence of machine learning methods, compare them on training, cross-validation and out-of-bag error, and finally evaluate on a held-out test set.

## What's in here

| File | Purpose |
|---|---|
| `DS_Exam1_2025.R` | Complete solution script, unchanged from submission |
| `README.md` | This file |

The exam datasets (`Data_DS_Exam1_2025.RData`, `Data_DS_Exam1_2025_pre_processed.RData`) are course material and are not included.

## Exam structure and how the script addresses it

**Q1 – Preprocessing (20 pts)**
- Drop features with >5% missing values; report remaining feature count
- Median imputation for numeric features; mode imputation for categorical features
- Outlier treatment for `x1`: values more than 3 SD from the mean replaced with the median, with before/after histograms and min/max
- Remove observations with missing `y`; train/test split (first 5000 obs = train)

**Q2 – Linear models (24 pts)**
- OLS with all features (categoricals as dummies): adjusted R², significant features at 5%, interpretation of `x8` coefficients
- Lasso via `glmnet` with 10-fold CV (seed 1) on a manual 50-point equi-spaced λ grid on [0, 0.04]; CV-MSE vs log(λ) plot; λ_min and the zero-coefficient features
- Sparse Lasso: λ chosen so exactly 20 features are retained
- Comparison table of training MSE and 10-fold CV MSE across the three models

**Q3 – Tree-based methods (26 pts)**
- Large regression tree (`tree`, `mindev = 0.002`): terminal nodes, split variables, training MSE
- Pruning via 5-fold CV (seed 1); CV-MSE vs tree size plot; pruned tree plot and intuition for the first three splits
- Bagging (`randomForest`, `mtry = p`, 200 trees, seed 1): OOB MSE vs number of trees; best tree count; training and OOB MSE for both 200-tree and best model
- Top-10 variable importance for the best bagging model, compared against the pruned tree's split variables

**Q4 – Neural networks (18 pts)**
- Data prep with dummy encoding; first 3000 training obs for fitting, remainder for validation
- Baseline NN (Keras/TensorFlow, seed 1): 1 hidden layer of 20 ReLU units, linear output, MSE loss, RMSprop, batch 32, 50 epochs, checkpoint on lowest validation MSE; training-progress plot
- Custom NN: two hidden layers (64, 32) with L2 regularization and 30% dropout, same training protocol

**Q5 – Evaluation (12 pts)**
- Model selection on validation / CV / OOB error
- Test-set MSE for every model (OLS, CV-Lasso, sparse Lasso, pruned tree, bagging, both NNs) in a single ranked table
- Discussion against the true data-generating process (a piecewise tree structure in `x1`, `x2`, `x3`, `x8`, `x9` plus a linear term in `x4`–`x7`)

## Methods and packages

- Linear models and regularization: `stats::lm`, `glmnet`
- Cross-validation: `caret`, `cv.glmnet`, `tree::cv.tree`
- Trees and ensembles: `tree`, `randomForest`
- Neural networks: `keras`, `tensorflow` (via `reticulate`)
- Data handling and plots: `dplyr`, `tidyr`, `ggplot2`, base graphics

## Running it

1. Place the two `.RData` files in the working directory set by `setwd()` near the top of the script.
2. For Q4, install the Python backend once in the R console: `reticulate::install_miniconda()` then `tensorflow::install_tensorflow()`, then restart R.
3. Run the script top to bottom. All seeds are set as the exam specifies, so reported numbers are reproducible.

## Note

The script is the exact file submitted for grading. It has not been refactored or cleaned up, so it reads as it was written under exam conditions.
