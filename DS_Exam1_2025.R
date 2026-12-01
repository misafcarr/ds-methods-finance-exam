# =========================
# DS Exam 1 2025
# Author: Misa Carr
# Course: Data Science Methods in Finance
# Date: December 15, 2025
# =========================

# =========================
# Install Required Packages
# =========================
install.packages("dplyr")
install.packages("tidyr")
install.packages("ggplot2")
install.packages("glmnet")
install.packages("tree")
install.packages("randomForest")
install.packages("caret")
install.packages("rstudioapi")
install.packages("keras")
install.packages("tensorflow")

# =========================
# Load Packages
# =========================
library(dplyr)
library(tidyr)
library(ggplot2)
library(glmnet)
library(tree)
library(randomForest)
library(caret)
library(rstudioapi)
library(keras)
library(tensorflow)

# =========================
# Initialize Workspace
# =========================
rm(list = ls())
cat("\014")

# SET WORKING DIRECTORY HERE
# (Change this path if needed)
setwd("~/Downloads")

# =========================
# Load Raw Exam Data for Q1
# =========================
load("Data_DS_Exam1_2025.RData")
ls() 

# Expected objects after load():
# [1] "data_raw" "exam_data"

# Assign dataset explicitly
data_raw <- exam_data

# =========================
# Question 1.1: Features with >5% Missing Values
# =========================

# Compute percentage of missing values per column
missing_pct <- sapply(data_raw, function(x) mean(is.na(x)))

# Identify columns with >5% missing values
features_missing_gt5 <- names(missing_pct[missing_pct > 0.05])

# Report columns to drop
cat("Q1.1 - Features with >5% missing (count):", length(features_missing_gt5), "\n")
print(features_missing_gt5)

# Optional: show missing percentages for dropped features
print(round(missing_pct[features_missing_gt5], 4))

# Drop columns with excessive missingness
data_q1_1 <- data_raw[, !(names(data_raw) %in% features_missing_gt5)]

# Report number of remaining columns and features
remaining_cols <- ncol(data_q1_1)

if ("y" %in% names(data_q1_1)) {
  remaining_features <- remaining_cols - 1
} else {
  remaining_features <- remaining_cols
}

cat("Q1.1 - Remaining columns (incl. y if present):", remaining_cols, "\n")
cat("Q1.1 - Remaining features (excl. y if present):", remaining_features, "\n")

# =========================
# Question 1.2: Median Imputation for Numeric Features
# =========================

# Create a copy of the data after Q1.1
data_q1_2 <- data_q1_1

# Identify numeric features
numeric_vars <- names(data_q1_2)[sapply(data_q1_2, is.numeric)]

# Exclude target variable y from imputation if present
numeric_vars <- setdiff(numeric_vars, "y")

# Replace missing values in numeric features with their medians
for (v in numeric_vars) {
  med <- median(data_q1_2[[v]], na.rm = TRUE)
  data_q1_2[[v]][is.na(data_q1_2[[v]])] <- med
}

# Compute mean of the first 5 numeric features (after imputation)
first_5_features <- numeric_vars[1:5]
mean_first_5 <- sapply(first_5_features, function(v) mean(data_q1_2[[v]]))

# Report results
cat("Q1.2 - First 5 numeric features:\n")
print(first_5_features)

cat("Q1.2 - Mean of first 5 numeric features after median imputation:\n")
print(round(mean_first_5, 4))

# =========================
# Question 1.3: Mode Imputation for Categorical Variables
# =========================

# Create a copy of the data after Q1.2
data_q1_3 <- data_q1_2

# Identify categorical variables (factors or characters)
categorical_vars <- names(data_q1_3)[
  sapply(data_q1_3, function(x) is.factor(x) || is.character(x))
]

# Initialize results storage
mode_results <- data.frame(
  Variable = character(),
  Mode = character(),
  Mode_Frequency = numeric(),
  stringsAsFactors = FALSE
)

# Loop over categorical variables
for (v in categorical_vars) {
  
  # Exclude missing values when computing the mode
  non_missing <- data_q1_3[[v]][!is.na(data_q1_3[[v]])]
  
  # Compute mode
  tab <- table(non_missing)
  mode_value <- names(tab)[which.max(tab)]
  mode_freq <- max(tab)
  
  # Replace missing values with mode
  data_q1_3[[v]][is.na(data_q1_3[[v]])] <- mode_value
  
  # Store results
  mode_results <- rbind(
    mode_results,
    data.frame(
      Variable = v,
      Mode = mode_value,
      Mode_Frequency = mode_freq,
      stringsAsFactors = FALSE
    )
  )
}

# Report results
cat("Q1.3 - Mode and frequency for each categorical variable:\n")
print(mode_results)

# =========================
# Question 1.4: Outlier Adjustment for x1
# =========================

# Create a copy of the data after Q1.3
data_q1_4 <- data_q1_3

# Store x1 before adjustment
x1_before <- data_q1_4$x1

# Compute mean, sd, and median of x1
x1_mean <- mean(x1_before)
x1_sd <- sd(x1_before)
x1_median <- median(x1_before)

# Identify outliers (> 3 SD from mean)
outlier_idx <- abs(x1_before - x1_mean) > 3 * x1_sd

# Count number of outliers
n_outliers <- sum(outlier_idx)

cat("Number of outliers replaced:", n_outliers, "\n\n")

# Replace outliers with median
data_q1_4$x1[outlier_idx] <- x1_median

# Store x1 after adjustment
x1_after <- data_q1_4$x1

# Report min and max before and after
cat("Q1.4 - x1 summary BEFORE outlier adjustment:\n")
cat("Min:", min(x1_before), " Max:", max(x1_before), "\n\n")

cat("Q1.4 - x1 summary AFTER outlier adjustment:\n")
cat("Min:", min(x1_after), " Max:", max(x1_after), "\n")

# =========================
# Histograms
# =========================

par(mfrow = c(1, 2))

hist(x1_before,
     main = "x1 Before Outlier Adjustment",
     xlab = "x1",
     col = "lightgray",
     border = "white")

hist(x1_after,
     main = "x1 After Outlier Adjustment",
     xlab = "x1",
     col = "lightblue",
     border = "white")

par(mfrow = c(1, 1))

# =========================
# Question 1.5: Remove Missing Target Observations
# =========================

# Create a copy of the data after Q1.4
data_q1_5 <- data_q1_4

# Count observations before removal
n_before <- nrow(data_q1_5)

# Remove observations with missing target y
data_q1_5 <- data_q1_5[!is.na(data_q1_5$y), ]

# Count observations after removal
n_after <- nrow(data_q1_5)

# Compute mean of y after removal
mean_y <- mean(data_q1_5$y)

# Report results
cat("Q1.5 - Observations before removing missing y:", n_before, "\n")
cat("Q1.5 - Observations after removing missing y:", n_after, "\n")
cat("Q1.5 - Mean of y after removal:", round(mean_y, 4), "\n")

# ================================
# Question 1.6: Train-Test Split
# ================================

# Split data
train_data <- data_q1_5[1:5000, ]
test_data  <- data_q1_5[5001:nrow(data_q1_5), ]

# Compute mean of target variable y
mean_y_train <- mean(train_data$y)
mean_y_test  <- mean(test_data$y)

# Report results
cat("Q1.6 - Mean of y in training data:", round(mean_y_train, 4), "\n")
cat("Q1.6 - Mean of y in test data:", round(mean_y_test, 4), "\n")

# ====================================
# Load Preprocessed Exam Data for Q2-Q5
# =====================================

# Load training data for Question 2
load("Data_DS_Exam1_2025_pre_processed.RData")

# Inspect objects
ls()

# ================================
# Question 2.1: Linear Regression
# ================================

# Ensure categorical variables are factors
train_data$x8  <- as.factor(train_data$x8)
train_data$x9  <- as.factor(train_data$x9)
train_data$x10 <- as.factor(train_data$x10)

# Fit linear regression using all features
lm_full <- lm(y ~ ., data = train_data)

# Model summary
summary_lm <- summary(lm_full)

# Report adjusted R-squared
adj_r2 <- summary_lm$adj.r.squared
cat("Q2.1 - Adjusted R-squared:", round(adj_r2, 4), "\n")

# Identify variables significant at 5% level
sig_vars <- rownames(summary_lm$coefficients)[
  summary_lm$coefficients[, 4] < 0.05
]

cat("Q2.1 - Significant variables at 5% level:\n")
print(sig_vars)

# Extract coefficients for x8 (categorical)
cat("Q2.1 - Coefficients for x8:\n")
print(summary_lm$coefficients[grep("^x8", rownames(summary_lm$coefficients)), ])

# =========================
# Question 2.2: Training MSE
# =========================

# Predict y on training data
y_hat_train <- predict(lm_full, newdata = train_data)

# Compute mean squared prediction error
mse_train <- mean((train_data$y - y_hat_train)^2)

# Report result
cat("Q2.2 - Training Mean Squared Error (MSE):", round(mse_train, 4), "\n")

# ==========================================================
# Question 2.3: Lasso Regression with 10-fold Cross-Validation
# ==========================================================
# Objective:
# - Fit a Lasso model (alpha = 1) using glmnet
# - Set seed = 1 and use 10-fold cross-validation
# - Use a manually specified, equally spaced lambda grid
#   with 50 values between 0 and 0.04
# - Plot CV MSE against log(lambda)
# - Report the lambda that minimizes CV error
# - Report ALL features with beta coefficient equal to 0
#   at the optimal lambda

set.seed(1)

# 1) Construct design matrix X (including dummy variables)
#    Remove intercept because glmnet includes it by default
x <- model.matrix(y ~ ., data = train_data)[, -1]
y_vec <- train_data$y

# 2) Manually specified lambda grid (50 equally spaced points in [0, 0.04])
lambda_grid <- seq(0, 0.04, length.out = 50)

# 3) Fit Lasso with 10-fold cross-validation
cv_lasso <- cv.glmnet(
  x = x,
  y = y_vec,
  alpha = 1,            # Lasso penalty
  lambda = lambda_grid, # Manual lambda grid
  nfolds = 10,
  standardize = TRUE
)

# 4) Lambda that minimizes cross-validation error
lambda_min <- cv_lasso$lambda.min
cat("Q2.3 - Lambda minimizing CV error:", lambda_min, "\n")

# 5) Plot CV MSE against log(lambda)
plot(log(cv_lasso$lambda), cv_lasso$cvm, type = "b",
     xlab = "log(lambda)",
     ylab = "Cross-Validation MSE",
     main = "Q2.3 - 10-fold CV MSE vs log(lambda)")
abline(v = log(lambda_min), lty = 2)

# 6) Identify ALL features with beta coefficient = 0 at lambda.min
coef_at_lambda_min <- coef(cv_lasso, s = "lambda.min")

features_beta_zero <- rownames(coef_at_lambda_min)[
  as.vector(coef_at_lambda_min) == 0
]

# Remove intercept if present
features_beta_zero <- setdiff(features_beta_zero, "(Intercept)")

# Report results
cat("Q2.3 - Features with beta coefficient equal to 0:\n")
print(features_beta_zero)
cat("Q2.3 - Number of features with beta = 0:",
    length(features_beta_zero), "\n")

# ==========================================================
# Question 2.4: Sparse CV-Lasso Model (Exactly 20 Features)
# ==========================================================
# Objective:
# - Select lambda such that exactly 20 features have non-zero
#   coefficients in the CV-Lasso solution
# - Report the corresponding lambda
# - Report ALL features with beta coefficient equal to 0

# 1) Extract coefficient matrix along the lambda path
coef_path <- coef(cv_lasso$glmnet.fit)  # columns correspond to lambdas

# 2) Count number of non-zero coefficients at each lambda
#    (exclude intercept)
num_nonzero <- apply(coef_path[-1, , drop = FALSE], 2, function(b) sum(b != 0))

# 3) Find lambda index where exactly 20 features are selected
idx_20 <- which(num_nonzero == 20)[1]

# Corresponding lambda
lambda_20 <- cv_lasso$glmnet.fit$lambda[idx_20]
cat("Q2.4 - Lambda selecting exactly 20 features:", lambda_20, "\n")

# 4) Extract coefficients at this lambda
coef_20 <- coef(cv_lasso$glmnet.fit, s = lambda_20)

# 5) Identify ALL features with beta = 0
features_beta_zero_20 <- rownames(coef_20)[as.vector(coef_20) == 0]
features_beta_zero_20 <- setdiff(features_beta_zero_20, "(Intercept)")

# Report results
cat("Q2.4 - Features with beta coefficient equal to 0:\n")
print(features_beta_zero_20)
cat("Q2.4 - Number of features with beta = 0:",
    length(features_beta_zero_20), "\n")

# ==================================================
# Question 2.5: Training MSE and 10-fold CV MSE
# ==================================================

# ---------- Linear model (Q2.1) ----------

# Training MSE
mse_lm_train <- mean((train_data$y - predict(lm_full, train_data))^2)

# 10-fold CV MSE
set.seed(1)
cv_lm <- caret::train(
  y ~ .,
  data = train_data,
  method = "lm",
  trControl = caret::trainControl(method = "cv", number = 10)
)
mse_lm_cv <- cv_lm$results$RMSE^2

# ---------- Lasso (CV-optimal lambda, Q2.3) ----------

# Training MSE
y_hat_lasso <- predict(cv_lasso$glmnet.fit, x, s = lambda_min)
mse_lasso_train <- mean((y_vec - y_hat_lasso)^2)

# 10-fold CV MSE
mse_lasso_cv <- min(cv_lasso$cvm)

# ---------- Sparse Lasso (20 features, Q2.4) ----------

# Training MSE
y_hat_lasso_20 <- predict(cv_lasso$glmnet.fit, x, s = lambda_20)
mse_lasso_20_train <- mean((y_vec - y_hat_lasso_20)^2)

# 10-fold CV MSE
idx_20 <- which(cv_lasso$lambda == lambda_20)
mse_lasso_20_cv <- cv_lasso$cvm[idx_20]

# ---------- Summary table ----------

results_q25 <- data.frame(
  Model = c("Linear (all features)",
            "Lasso (CV-optimal λ)",
            "Sparse Lasso (20 features)"),
  Training_MSE = c(mse_lm_train,
                   mse_lasso_train,
                   mse_lasso_20_train),
  CV_MSE = c(mse_lm_cv,
             mse_lasso_cv,
             mse_lasso_20_cv)
)
print(results_q25)

# ==================================================
# Question 3.1: Regression Tree (tree package)
# ==================================================
# Objective:
# - Fit a regression tree on training data to predict y
# - Use mindev = 0.002 to grow a large tree
# - Report: (i) # terminal nodes, (ii) features used, (iii) training MSE

library(tree)

set.seed(1)

# 1) Fit regression tree (large tree via small mindev)
tree_fit <- tree(y ~ ., data = train_data, mindev = 0.002)

# 2) Number of terminal nodes (leaves)
num_terminal_nodes <- sum(tree_fit$frame$var == "<leaf>")
cat("Q3.1 - Number of terminal nodes:", num_terminal_nodes, "\n")

# 3) Features used in tree construction (split variables)
split_vars <- unique(tree_fit$frame$var[tree_fit$frame$var != "<leaf>"])
split_vars <- sort(split_vars)
cat("Q3.1 - Features used in tree splits:\n")
print(split_vars)

# 4) Training MSE
y_hat_tree <- predict(tree_fit, newdata = train_data)
mse_tree_train <- mean((train_data$y - y_hat_tree)^2)
cat("Q3.1 - Training MSE (tree):", round(mse_tree_train, 4), "\n")

# ==================================================
# Question 3.2: Prune the tree using 5-fold CV
# ==================================================
# Objective:
# - Use 5-fold cross-validation (seed = 1) to find optimal tree size
# - Plot CV mean squared prediction error vs tree size
# - Choose the tree size that minimizes CV error

set.seed(1)

# 1) 5-fold cross-validation for tree size selection
# NOTE: for regression trees, cv.tree reports "dev" (CV deviance ≈ CV SSE)
cv_tree <- cv.tree(tree_fit, K = 5)

# Extract tree sizes and CV deviance
sizes <- cv_tree$size
cv_dev <- cv_tree$dev

# Convert CV deviance (≈ SSE) to CV MSE by dividing by number of observations
n_train <- nrow(train_data)
cv_mse <- cv_dev / n_train

# 2) Plot CV MSE vs tree size
plot(sizes, cv_mse, type = "b",
     xlab = "Tree size (number of terminal nodes)",
     ylab = "5-fold CV MSE",
     main = "Q3.2 - 5-fold CV MSE vs Tree Size")

# 3) Choose optimal tree size (min CV MSE)
best_idx <- which.min(cv_mse)
best_size <- sizes[best_idx]
best_cv_mse <- cv_mse[best_idx]

cat("Q3.2 - Optimal tree size (min CV MSE):", best_size, "\n")
cat("Q3.2 - Minimum 5-fold CV MSE:", round(best_cv_mse, 4), "\n")

# 4) Prune the tree to the chosen size
pruned_tree <- prune.tree(tree_fit, best = best_size)

# ==================================================
# Question 3.3: Pruned tree MSE (train + CV) + compare
# ==================================================
# Objective:
# - Report training MSE for the pruned tree chosen in Q3.2
# - Report the corresponding 5-fold CV MSE
# - Compare against linear + lasso models from Q2.4/Q2.5 and choose a model

# ---- (A) Pruned tree training MSE ----
y_hat_pruned_train <- predict(pruned_tree, newdata = train_data)
mse_tree_train <- mean((train_data$y - y_hat_pruned_train)^2)

cat("Q3.3 - Pruned tree size (terminal nodes):", best_size, "\n")
cat("Q3.3 - Training MSE (pruned tree):", round(mse_tree_train, 4), "\n")

# ---- (B) Pruned tree CV MSE ----
# You already computed this in Q3.2 as best_cv_mse (CV deviance / n_train)
mse_tree_cv <- best_cv_mse
cat("Q3.3 - 5-fold CV MSE (pruned tree):", round(mse_tree_cv, 4), "\n")

# ---- (C) Compare to linear models (from Q2.5 outputs you already printed) ----
# Using your shown values:
mse_lm_train       <- 2.672832
mse_lasso_train    <- 2.678655
mse_lasso20_train  <- 2.699678

mse_lm_cv          <- 2.716389
mse_lasso_cv       <- 2.718904
mse_lasso20_cv     <- 2.727195

results_q33 <- data.frame(
  Model = c("Linear (all features)",
            "Lasso (CV-optimal λ)",
            "Sparse Lasso (20 features)",
            paste0("Pruned Tree (size = ", best_size, ")")),
  Training_MSE = c(mse_lm_train, mse_lasso_train, mse_lasso20_train, mse_tree_train),
  CV_MSE       = c(mse_lm_cv, mse_lasso_cv, mse_lasso20_cv, mse_tree_cv)
)

cat("\nQ3.3 - Comparison table:\n")
print(results_q33)

# =======================
# Q3.4: Pruned tree + first 3 split rules
# =======================

# 1) Plot (cleaner)
plot(pruned_tree)
text(pruned_tree, pretty = 0, cex = 0.55)
title("Q3.4 - Pruned Regression Tree")

# 2) Extract first 3 split rules from printed tree output (robust)
tree_txt <- capture.output(print(pruned_tree))

# keep only lines that contain a split rule (has "<")
split_lines <- tree_txt[grepl("<", tree_txt)]

# first 3 splits (top of the tree)
first3 <- head(trimws(split_lines), 3)

cat("\nQ3.4 - First 3 splits (top of tree):\n")
print(first3)

# =========================
# Question 3.5: Bagging
# =========================

set.seed(1)

# number of predictors (exclude y)
p <- ncol(train_data) - 1

# Bagging = randomForest with mtry = p (use all predictors at each split)
bag_model <- randomForest::randomForest(
  y ~ .,
  data = train_data,
  mtry = p,
  ntree = 200,
  importance = TRUE
)

# OOB MSE for each number of trees
oob_mse <- bag_model$mse

# Plot OOB MSE vs number of trees
plot(
  oob_mse,
  type = "l",
  lwd = 2,
  xlab = "Number of Trees",
  ylab = "OOB Mean Squared Error",
  main = "Q3.5 - Bagging: OOB MSE vs Number of Trees"
)

# Final OOB MSE
cat("Q3.5 - Final OOB MSE (200 trees):", tail(oob_mse, 1), "\n")

# =========================
# Question 3.6: Best bagging model + comparison
# =========================

# (Assumes you already created: train_data, bag_model, oob_mse <- bag_model$mse)
# If not defined yet:
oob_mse <- bag_model$mse

# 1) Best number of trees (minimum OOB MSE)
best_ntree <- which.min(oob_mse)
best_oob_mse <- oob_mse[best_ntree]

cat("Q3.6 - Best ntree (min OOB MSE):", best_ntree, "\n")
cat("Q3.6 - Min OOB MSE:", best_oob_mse, "\n\n")

# 2) Bagging with 200 trees: Training MSE + OOB MSE
pred_train_200 <- predict(bag_model, newdata = train_data)
train_mse_200 <- mean((train_data$y - pred_train_200)^2)
oob_mse_200 <- tail(oob_mse, 1)

cat("Q3.6 - Bagging (200 trees) Training MSE:", train_mse_200, "\n")
cat("Q3.6 - Bagging (200 trees) OOB MSE:", oob_mse_200, "\n\n")

# 3) Refit BEST bagging model (seed = 1 as instructed)
set.seed(1)
p <- ncol(train_data) - 1

bag_best <- randomForest::randomForest(
  y ~ .,
  data = train_data,
  mtry = p,
  ntree = best_ntree,
  importance = TRUE
)

pred_train_best <- predict(bag_best, newdata = train_data)
train_mse_best <- mean((train_data$y - pred_train_best)^2)
oob_mse_best <- tail(bag_best$mse, 1)

cat("Q3.6 - Best Bagging (", best_ntree, " trees) Training MSE:", train_mse_best, "\n", sep="")
cat("Q3.6 - Best Bagging (", best_ntree, " trees) OOB MSE:", oob_mse_best, "\n\n", sep="")

# 4) Comparison table vs other models (edit variable names if yours differ)
results_q36 <- data.frame(
  Model = c(
    "Linear model (all features)",
    "CV Lasso (lambda.min)",
    "Regression tree (pruned) - CV",
    "Bagging (200 trees)",
    paste0("Bagging (best, ", best_ntree, " trees)")
  ),
  Training_MSE = c(
    mse_lm_train,
    mse_lasso_train,     # <- if your object is named differently, swap here
    mse_tree_train,
    train_mse_200,
    train_mse_best
  ),
  CV_or_OOB_MSE = c(
    mse_lm_cv,
    mse_lasso_cv,        # <- if your object is named differently, swap here
    mse_tree_cv,
    oob_mse_200,
    oob_mse_best
  )
)

print(results_q36)

# =========================
# Question 3.7: Variable Importance (Best Bagging Model)
# =========================
# Objective:
# 1) Identify the 10 most important predictors in the best bagging model
#    (selected in Q3.6 based on lowest OOB MSE).
# 2) Compare these variables to those used in the pruned regression tree
#    from Q3.2 / Q3.4.

# -------------------------
# Extract variable importance from best bagging model
# -------------------------
# For regression random forests, importance() reports:
# - %IncMSE: increase in OOB MSE when variable is permuted (preferred)
# - IncNodePurity: total reduction in RSS from splits on that variable

imp_mat <- randomForest::importance(bag_best)

# Prefer %IncMSE if available
if ("%IncMSE" %in% colnames(imp_mat)) {
  importance_vals <- imp_mat[, "%IncMSE"]
  importance_measure <- "%IncMSE"
} else {
  importance_vals <- imp_mat[, "IncNodePurity"]
  importance_measure <- "IncNodePurity"
}

# Create importance data frame
imp_df <- data.frame(
  Feature = rownames(imp_mat),
  Importance = as.numeric(importance_vals)
)

# -------------------------
# Top 10 most important variables
# -------------------------
top10_imp <- imp_df[order(-imp_df$Importance), ][1:10, ]

cat("Q3.7 - Top 10 features by", importance_measure, "(best bagging model):\n")
print(top10_imp, row.names = FALSE)

# -------------------------
# Variables used in pruned regression tree
# -------------------------
# Extract variables appearing in split rules (exclude terminal nodes)
tree_vars <- sort(unique(pruned_tree$frame$var))
tree_vars <- tree_vars[tree_vars != "<leaf>"]

cat("\nQ3.7 - Variables used in pruned regression tree:\n")
print(tree_vars)

# -------------------------
# Compare bagging vs pruned tree variables
# -------------------------
overlap_vars <- intersect(top10_imp$Feature, tree_vars)

cat("\nQ3.7 - Overlap between Top 10 bagging features and pruned tree variables:\n")
print(overlap_vars)

cat("\nQ3.7 - Number of overlapping variables:",
    length(overlap_vars), "out of 10\n")

# ===================================================
# Question 4.1: Data prep + Train/Validation split (NN)
# ====================================================
# =============================
# TensorFlow + Keras Setup
# =============================

# 1) Run the below commands **once only** in the R Console (NOT in your script)

# To install the Miniconda environment for TensorFlow
# Install the Miniconda package via reticulate
# Run manually in the console: library(reticulate) install_miniconda()
# This will install Miniconda, the Python environment for TensorFlow.
# Note: You only need to do this once.
# Ensure that you're in an active internet connection and allow the download

# 2) Install TensorFlow for R
# Manually run the following command in the console to install TensorFlow
# Run manually in the console: library(tensorflow) install_tensorflow()
# This will download TensorFlow for R and necessary Python dependencies
# Run this command only once to ensure the environment is correctly set up.

# 3) Restart the R session after successful installation to apply changes
# Go to Session → Restart R (very important!)
# This ensures that Python bindings are properly loaded for use in the R environment.

# After this, you can start running your neural network code in the script.
# You should no longer need to run the above setup again unless a fresh environment is needed.

# Seed (as instructed)
tensorflow::tf$random$set_seed(1)

# --- 1) Make sure qualitative variables become dummies (one-hot) ---
# model.matrix() handles factors/characters -> dummy vars automatically
X_all <- model.matrix(y ~ . , data = train_data)[, -1]   # drop intercept
y_all <- train_data$y

# --- 2) Split: first 3000 train, rest validation ---
idx_train <- 1:3000
idx_val   <- (3001:nrow(train_data))

X_train <- X_all[idx_train, , drop = FALSE]
y_train <- y_all[idx_train]

X_val   <- X_all[idx_val, , drop = FALSE]
y_val   <- y_all[idx_val]

# --- 3) Report mean(y) in each set ---
cat("Q4.1 - Mean of y (training set, first 3000):", mean(y_train), "\n")
cat("Q4.1 - Mean of y (validation set, remaining):", mean(y_val), "\n")

############################################################
# Q4.2 – Neural Network (1 Hidden Layer, 20 Neurons)
############################################################

# ==========================================================
# 1) Libraries + Seed (as instructed)
# ==========================================================
library(tensorflow)
library(keras)

tensorflow::tf$random$set_seed(1)

# ==========================================================
# 2) Define Neural Network Architecture
#    - 1 hidden layer
#    - 20 neurons
#    - ReLU activation (hidden layer)
#    - Linear activation (output layer for regression)
# ==========================================================
# 2) Define Neural Network Architecture (NO pipes)
nn_model <- keras_model_sequential()
nn_model$add(layer_input(shape = ncol(X_train)))
nn_model$add(layer_dense(units = 20, activation = "relu"))
nn_model$add(layer_dense(units = 1, activation = "linear"))
# ==========================================================
# 3) Compile Model
#    - Loss: MSE
#    - Optimizer: RMSprop
# ==========================================================
nn_model$compile(
  optimizer = optimizer_rmsprop(),
  loss = "mse",
  metrics = "mse"
)
# ==========================================================
# 4) Callback: Save Model with Lowest Validation Error
# ==========================================================
checkpoint_cb <- callback_model_checkpoint(
  filepath = "best_nn_model.keras",
  monitor = "val_mse",
  save_best_only = TRUE,
  mode = "min",
  verbose = 0
)
# ==========================================================
# 5) Train Neural Network
#    - Epochs: 50
#    - Batch size: 32
# ==========================================================
history <- nn_model$fit(
  x = X_train,
  y = y_train,
  validation_data = list(X_val, y_val),
  epochs = 50,
  batch_size = 32,
  callbacks = list(checkpoint_cb),
  verbose = 0
)
# ==========================================================
# 6) Plot Training Progress (Training vs Validation MSE)
# ==========================================================
plot(
  history$metrics$mse,
  type = "l",
  lwd = 2,
  xlab = "Epoch",
  ylab = "MSE",
  main = "Q4.2 – Neural Network Training Progress"
)

lines(history$metrics$val_mse, lwd = 2, lty = 2)

legend(
  "topright",
  legend = c("Training MSE", "Validation MSE"),
  lty = c(1, 2),
  lwd = 2
)
# ==========================================================
# 7) Extract Best Model Results
#    - Best epoch
#    - Training MSE
#    - Validation MSE
# ==========================================================
best_nn <- load_model("best_nn_model.keras")

val_mse <- history$metrics$val_mse
best_epoch <- which.min(val_mse)

best_train_mse <- history$metrics$mse[best_epoch]
best_val_mse   <- val_mse[best_epoch]

cat("Q4.2 - Best epoch:", best_epoch, "\n")
cat("Q4.2 - Training MSE at best epoch:", best_train_mse, "\n")
cat("Q4.2 - Validation MSE at best epoch:", best_val_mse, "\n")

# ==========================================================
# Q4.2: Neural Network (1 hidden layer, 20 neurons)
# - Hidden activation: ReLU
# - Output activation: linear (regression)
# - Loss: MSE
# - Optimizer: RMSprop
# - Batch size: 32
# - Epochs: 50
# - Save best model (lowest validation MSE)
# ==========================================================

library(tensorflow) #section level reproducibility
library(keras) #section level reproducibility

# ==========================================================
# 0) Seed
# ==========================================================
tensorflow::tf$random$set_seed(1)
# ==========================================================
# 1) Define model
# ==========================================================
nn_model <- keras_model_sequential()
nn_model$add(layer_dense(units = 20, activation = "relu", input_shape = ncol(X_train)))
nn_model$add(layer_dense(units = 1, activation = "linear"))  # linear output for regression
# ==========================================================
# 2) Compile model
# ==========================================================
nn_model$compile(
  optimizer = optimizer_rmsprop(),
  loss = "mse",
  metrics = list("mse")
)
# ==========================================================
# 3) Callback: save best model (lowest validation MSE)
# ==========================================================
checkpoint_cb <- callback_model_checkpoint(
  filepath = "best_nn_model.keras",
  monitor = "val_mse",
  save_best_only = TRUE,
  mode = "min",
  verbose = 0
)
# ==========================================================
# 4) Fit model
# ---- Fix input types for keras/tensorflow ----
# ==========================================================
# Remove dimnames (sometimes trips reticulate)
dimnames(X_train) <- NULL
dimnames(X_val)   <- NULL

# Force base numeric matrix + float32 tensors
X_train_tf <- tensorflow::tf$convert_to_tensor(as.matrix(X_train), dtype = tensorflow::tf$float32)
X_val_tf   <- tensorflow::tf$convert_to_tensor(as.matrix(X_val),   dtype = tensorflow::tf$float32)

y_train_tf <- tensorflow::tf$convert_to_tensor(as.numeric(y_train), dtype = tensorflow::tf$float32)
y_val_tf   <- tensorflow::tf$convert_to_tensor(as.numeric(y_val),   dtype = tensorflow::tf$float32)

epochs_i    <- as.integer(50)
batch_size_i<- as.integer(32)
verbose_i   <- as.integer(0)

val_tuple <- reticulate::tuple(X_val_tf, y_val_tf)

history <- nn_model$fit(
  x = X_train_tf, y = y_train_tf,
  validation_data = val_tuple,
  epochs = epochs_i,
  batch_size = batch_size_i,
  callbacks = list(checkpoint_cb),
  verbose = verbose_i
)
# ==========================================================
# 5) Plot training progress (Training vs Validation MSE)
#    NOTE: In keras3/reticulate, metrics are stored in history$history
# ==========================================================
hist <- history$history

plot(unlist(hist$mse), type = "l", xlab = "Epoch", ylab = "MSE")
lines(unlist(hist$val_mse), type = "l")
legend("topright", legend = c("Train MSE", "Val MSE"), lty = 1)
# ==========================================================
# 6) Extract best epoch + report train/val MSE at best epoch
# ==========================================================
val_mse <- unlist(hist$val_mse)
train_mse <- unlist(hist$mse)

best_epoch <- which.min(val_mse)
best_train_mse <- train_mse[best_epoch]
best_val_mse   <- val_mse[best_epoch]

cat("Q4.2 - Best epoch:", best_epoch, "\n")
cat("Q4.2 - Training MSE at best epoch:", best_train_mse, "\n")
cat("Q4.2 - Validation MSE at best epoch:", best_val_mse, "\n")

# ==========================================================
# Q4.3: Improved Neural Network (Regularization)
# ==========================================================

# ==========================================================
# 1) Setup + Motivation (brief)
#    - Increase capacity (2 hidden layers)
#    - Reduce overfitting (L2 + Dropout)
# ==========================================================
tensorflow::tf$random$set_seed(1)

# (Reuse same input-type fix as Q4.2)
dimnames(X_train) <- NULL
dimnames(X_val)   <- NULL

X_train_tf <- tensorflow::tf$convert_to_tensor(as.matrix(X_train), dtype = tensorflow::tf$float32)
X_val_tf   <- tensorflow::tf$convert_to_tensor(as.matrix(X_val),   dtype = tensorflow::tf$float32)
y_train_tf <- tensorflow::tf$convert_to_tensor(as.numeric(y_train), dtype = tensorflow::tf$float32)
y_val_tf   <- tensorflow::tf$convert_to_tensor(as.numeric(y_val),   dtype = tensorflow::tf$float32)

val_tuple <- reticulate::tuple(X_val_tf, y_val_tf)
# ==========================================================
# 2) Model: 2 hidden layers + L2 + Dropout (ReLU), Linear output
# ==========================================================
nn_43 <- keras_model_sequential()

nn_43$add(layer_dense(
  units = 64,
  activation = "relu",
  input_shape = ncol(X_train),
  kernel_regularizer = keras$regularizers$l2(0.001)
))

nn_43$add(layer_dropout(rate = 0.30))

nn_43$add(layer_dense(
  units = 32,
  activation = "relu",
  kernel_regularizer = keras$regularizers$l2(0.001)
))

nn_43$add(layer_dropout(rate = 0.30))

nn_43$add(layer_dense(units = 1, activation = "linear"))
# ==========================================================
# 3) Compile (MSE loss, RMSprop optimizer)
# ==========================================================
nn_43$compile(
  optimizer = optimizer_rmsprop(),
  loss = "mse",
  metrics = list("mse")
)
# ==========================================================
# 4) Fit (50 epochs, batch=32) + save best validation model
# ==========================================================
cp_43 <- callback_model_checkpoint(
  filepath = "best_nn_q43.keras",
  monitor = "val_mse",
  save_best_only = TRUE,
  mode = "min",
  verbose = 0
)

hist_43 <- nn_43$fit(
  x = X_train_tf, y = y_train_tf,
  validation_data = val_tuple,
  epochs = as.integer(50),
  batch_size = as.integer(32),
  callbacks = list(cp_43),
  verbose = 0
)
# ==========================================================
# 5) Plot training progress (Train vs Val MSE)
# ==========================================================
h43 <- hist_43$history
plot(unlist(h43$mse), type = "l", xlab = "Epoch", ylab = "MSE")
lines(unlist(h43$val_mse), type = "l")
legend("topright", legend = c("Train MSE", "Val MSE"), lty = 1)
# ==========================================================
# 6) Report best epoch + errors (min validation MSE)
# ==========================================================
val_mse_43   <- unlist(h43$val_mse)
train_mse_43 <- unlist(h43$mse)

best_epoch_43 <- which.min(val_mse_43)
best_train_43 <- train_mse_43[best_epoch_43]
best_val_43   <- val_mse_43[best_epoch_43]

cat("Q4.3 - Best epoch (min Val MSE):", best_epoch_43, "\n")
cat("Q4.3 - Train MSE @ best epoch:", best_train_43, "\n")
cat("Q4.3 - Val MSE @ best epoch:", best_val_43, "\n")

# ==========================================================
# Q5.1 (Conceptual):
# Comparison is based on validation/CV/OOB errors from earlier questions.
# (No test set is used here; test errors are computed in Q5.2.)
# ==========================================================

# ============================================================
# Q5.2: Test-set evaluation (compute test errors for ALL models)
# - Summarize in a table
# - Interpret relative to the model choice in Q5.1
# ============================================================

# -----------------------
# 0) Helper: test MSE
# -----------------------
mse <- function(y, yhat) mean((y - yhat)^2)

# -----------------------
# 1) Test set: y and X (data.frame for lm/tree/bagging)
# -----------------------
y_test_vec <- as.numeric(test_data$y)

# IMPORTANT: use the *same predictor set as training data*
feature_cols <- setdiff(names(train_data), "y")
X_test_df <- test_data[, feature_cols, drop = FALSE]

# -----------------------
# 2) Build aligned model matrices for glmnet / keras
# (ensures SAME columns + SAME order as training)
# -----------------------
X_train_mm <- model.matrix(y ~ . , data = train_data)[, -1, drop = FALSE]
X_test_mm  <- model.matrix(y ~ . , data = test_data )[, -1, drop = FALSE]

# add any missing cols in test that exist in train (set to 0)
missing_cols <- setdiff(colnames(X_train_mm), colnames(X_test_mm))
if (length(missing_cols) > 0) {
  X_test_mm <- cbind(X_test_mm, matrix(0, nrow = nrow(X_test_mm), ncol = length(missing_cols),
                                       dimnames = list(NULL, missing_cols)))
}

# drop any extra cols in test not used in train, then reorder to match train
X_test_mm <- X_test_mm[, colnames(X_train_mm), drop = FALSE]

# quick sanity checks (should pass)
stopifnot(ncol(X_test_mm) == ncol(X_train_mm))

# -----------------------
# 3) Linear regression test MSE
# -----------------------
yhat_lm <- as.numeric(predict(lm_full, newdata = X_test_df))
mse_lm_test <- mse(y_test_vec, yhat_lm)

# -----------------------
# 4) Lasso (glmnet CV) test MSE
# -----------------------
yhat_lasso <- as.numeric(predict(cv_lasso, newx = X_test_mm, s = "lambda.min"))
mse_lasso_test <- mse(y_test_vec, yhat_lasso)

# -----------------------
# 4b) Sparse Lasso (fixed sparsity, e.g., 20 nonzero coefs) test MSE
# -----------------------
# Uses the same cv_lasso object, but evaluates at your chosen lambda_20
# (lambda_20 should be the value that yields ~20 nonzero coefficients)
yhat_lasso20 <- as.numeric(predict(cv_lasso, newx = X_test_mm, s = lambda_20))
mse_lasso20_test <- mse(y_test_vec, yhat_lasso20)

# -----------------------
# 5) Pruned regression tree test MSE
# (use YOUR object name: pruned_tree OR tree_pruned — pick the one you have)
# -----------------------
yhat_tree <- as.numeric(predict(pruned_tree, newdata = X_test_df))  # <- change if needed
mse_tree_test <- mse(y_test_vec, yhat_tree)

# -----------------------
# 6) Bagging test MSE
# (use YOUR object name: bag_model OR bag_fit — pick the one you have)
# -----------------------
yhat_bag <- as.numeric(predict(bag_model, newdata = X_test_df))     # <- change if needed
mse_bag_test <- mse(y_test_vec, yhat_bag)

# -----------------------
# 7) Neural nets test MSE (4.2 + 4.3)
# (only if you want test performance for NNs too)
# -----------------------
# 4.2 baseline NN
yhat_nn42 <- as.numeric(nn_model$predict(X_test_mm))
mse_nn42_test <- mse(y_test_vec, yhat_nn42)

# 4.3 custom NN
yhat_nn43 <- as.numeric(nn_43$predict(X_test_mm))
mse_nn43_test <- mse(y_test_vec, yhat_nn43)

# -----------------------
# 8) Summary table
# -----------------------
results_test <- data.frame(
  Model = c("Linear (LM)", "Lasso (CV)", "Lasso (Sparse)", "Pruned tree", "Bagging", "NN (4.2)", "NN (4.3)"),
  Test_MSE = c(mse_lm_test, mse_lasso_test, mse_lasso20_test, mse_tree_test, mse_bag_test, mse_nn42_test, mse_nn43_test)
)

results_test <- results_test[order(results_test$Test_MSE), ]
print(results_test)

# ============================================================
# Q5.3: Conceptual comparison with true DGP
# No model is re-estimated here.
# This question is answered conceptually by comparing the
# known data-generating process to the model choice in Q5.1.
# ============================================================









