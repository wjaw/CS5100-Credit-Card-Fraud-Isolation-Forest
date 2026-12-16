# CS5100-Credit-Card-Fraud-Isolation-Forest
# Credit Card Fraud Detection Using Isolation Forest and Autoencoders

## Project Overview

This project investigates the effectiveness of two unsupervised anomaly detection algorithms for identifying fraudulent credit card transactions within a highly imbalanced dataset.

The two algorithms are:

- Isolation Forest
- Autoencoder Neural Network

The project uses chronological data splitting rather than random splitting to better reflect real-world fraud detection, where models learn from historical transactions and evaluate future activity.

## Project Objectives

- Implement Isolation Forest.
- Implement an Autoencoder.
- Evaluate fraud detection using chronological dataset partitions.
- Investigate hyperparameter tuning and feature selection.
- Compare detection performance.

## Dataset

The project uses the publicly available Credit Card Fraud Detection dataset provided by the Machine Learning Group at the Université Libre de Bruxelles (ULB).

Dataset link:

https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

The dataset contains:

- 284,807 credit card transactions
- 284,315 legitimate transactions
- 492 fraudulent transactions
- 30 numerical input features
- One binary classification label
- Approximately 0.173% fraudulent transactions

The dataset is not included in this repository because its size exceeds GitHub's standard individual file size limit.

### Download Instructions

1. Visit the Kaggle dataset link provided above.
2. Download the dataset.
3. Extract the downloaded ZIP file.
4. Create a folder named `data` in the project root directory if it does not already exist.
5. Place `creditcard.csv` inside the `data` folder.

The resulting file location should be:

```text
data/creditcard.csv
```

The original CSV file is required to reproduce the experiments.


### Dependencies

The primary dependencies are:

- NumPy
- Pandas
- Matplotlib
- Scikit-learn

## Data Preprocessing

Transactions are sorted chronologically using the Time feature and divided into training, validation, and testing datasets.

| Partition | Transactions | Fraudulent Transactions |
|---|---:|---:|
| Training | 199,364 | 384 |
| Validation | 42,721 | 56 |
| Testing | 42,722 | 52 |
| Total | 284,807 | 492 |

The training dataset is used to fit both models, the validation dataset is used for hyperparameter and threshold selection, and the test dataset is reserved for final evaluation.

Run the chronological data preprocessing script before executing the experiments.

The preprocessing procedure generates:

```text
data/chronological_splits.npz
```

Feature standardization is applied to the Autoencoder using statistics calculated exclusively from the training dataset.

## Model Implementations

### Isolation Forest

The custom Isolation Forest implementation includes:

- Recursive Isolation Tree construction
- Random subsampling without replacement
- Randomized feature and split selection
- Maximum tree depth restrictions
- Adjusted path length calculations
- Ensemble-based anomaly scoring

### Autoencoder

The custom Autoencoder implementation includes:

- Fully connected neural network layers
- He weight initialization
- ReLU activation functions
- Linear output activation
- Mean squared reconstruction loss
- Manual backpropagation
- Adam optimization
- Mini-batch training
- Reconstruction-based anomaly scoring

Neither model uses fraud labels during training. Labels are used during validation and final evaluation.

## Reproducing the Experiments

Execute the following commands from the project root directory after completing data preprocessing.

### 1. Initial Isolation Forest Evaluation

```bash
python -m experiments.run_isolation_forest
```

### 2. Initial Autoencoder Evaluation

```bash
python -m experiments.run_autoencoder
```

### 3. Hyperparameter Tuning

```bash
python -m experiments.tune_models
```

Eight configurations are evaluated by varying:

- Isolation Forest subsample size: 256 or 512
- Autoencoder latent dimensionality: 4 or 8
- Inclusion or exclusion of the Time feature

The best configuration of each algorithm is selected using validation average precision.

### 4. Final Test Evaluation

```bash
python -m experiments.final_evaluation
```

The selected models are evaluated on the held-out chronological test dataset using classification thresholds determined during validation.

### 5. Generate Experimental Figures

```bash
python -m experiments.generate_figures
```

Generated figures are saved in:

```text
results/figures/
```

## Repository Structure

```text
CS5100-Credit-Card-Fraud-Isolation-Forest/
|
|-- data/
|   |-- creditcard.csv              (download separately)
|   |-- chronological_splits.npz    (generated locally)
|
|-- src/
|   |-- isolation_tree.py
|   |-- isolation_forest.py
|   |-- autoencoder.py
|   |-- standardization.py
|
|-- experiments/
|   |-- run_isolation_forest.py
|   |-- run_autoencoder.py
|   |-- tune_models.py
|   |-- final_evaluation.py
|   |-- generate_figures.py
|
|-- tests/
|
|-- results/
|   |-- figures/
|   |-- hyperparameter_tuning.json
|   |-- final_test_results.json
|
|-- .gitignore
|-- requirements.txt
|-- README.md
```

## Author

William West