from pathlib import Path
import numpy as np
import pandas as pd


def chronological_split(df):
    """
    Split transactions chronologically: 70% training, 15% validation, 15% testing.
    """
    df = df.sort_values("Time").reset_index(drop=True)

    # Separate features and labels.
    X = df.drop(columns=["Class"])
    y = df["Class"]

    # Split boundaries.
    n = len(df)
    train_end = int(n * 0.70)
    val_end = int(n * 0.85)

    # Split features.
    X_train = X.iloc[:train_end].to_numpy(dtype=np.float64)
    X_val = X.iloc[train_end:val_end].to_numpy(dtype=np.float64)
    X_test = X.iloc[val_end:].to_numpy(dtype=np.float64)

    # Split labels.
    y_train = y.iloc[:train_end].to_numpy(dtype=np.int64)
    y_val = y.iloc[train_end:val_end].to_numpy(dtype=np.int64)
    y_test = y.iloc[val_end:].to_numpy(dtype=np.int64)

    return X_train, X_val, X_test, y_train, y_val, y_test


if __name__ == "__main__":

    project_root = Path(__file__).resolve().parent.parent
    data_path = project_root / "data" / "creditcard.csv"
    df = pd.read_csv(data_path)

    # Create splits.
    X_train, X_val, X_test, y_train, y_val, y_test = (
        chronological_split(df)
    )

    print("\n========== CHRONOLOGICAL SPLIT ==========")

    splits = {
        "Training": (X_train, y_train),
        "Validation": (X_val, y_val),
        "Testing": (X_test, y_test)
    }

    for name, (X, y) in splits.items():
        fraud_count = np.sum(y)
        legitimate_count = len(y) - fraud_count

        print(f"\n{name} Set")
        print("Transactions:", len(X))
        print("Features:", X.shape[1])
        print("Legitimate:", legitimate_count)
        print("Fraudulent:", fraud_count)
        print("Fraud percentage:", round(100 * fraud_count / len(y), 4), "%")

    # Save splits
    output_path = project_root / "data" / "chronological_splits.npz"

    np.savez_compressed(
        output_path,
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test
    )

    print("\nSaved splits to:", output_path)