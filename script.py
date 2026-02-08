
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_score
import joblib
import os
import argparse
import pandas as pd


def model_fn(model_dir: str):
    """Used by SageMaker inference to load the persisted model."""
    return joblib.load(os.path.join(model_dir, "model.joblib"))


if __name__ == "__main__":
    print("Starting training script...")

    parser = argparse.ArgumentParser()

    # Hyperparameters
    parser.add_argument("--n_estimators", type=int, default=100)
    parser.add_argument("--max_depth", type=int, default=None)
    parser.add_argument("--random_state", type=int, default=42)

    # SageMaker directories / channels
    parser.add_argument("--model_dir", type=str, default=os.environ.get("SM_MODEL_DIR"))
    parser.add_argument("--train", type=str, default=os.environ.get("SM_CHANNEL_TRAIN"))
    parser.add_argument("--test", type=str, default=os.environ.get("SM_CHANNEL_TEST"))

    # Filenames inside the channels
    parser.add_argument("--x-train", type=str, default="X_train.csv")
    parser.add_argument("--y-train", type=str, default="y_train.csv")
    parser.add_argument("--x-test", type=str, default="X_test.csv")
    parser.add_argument("--y-test", type=str, default="y_test.csv")

    args, _ = parser.parse_known_args()

    # Build file paths
    x_train_path = os.path.join(args.train, args.x_train)
    y_train_path = os.path.join(args.train, args.y_train)
    x_test_path  = os.path.join(args.test,  args.x_test)
    y_test_path  = os.path.join(args.test,  args.y_test)

    print(f"Hyperparameters: n_estimators={args.n_estimators}, max_depth={args.max_depth}, random_state={args.random_state}")
    print(f"Model directory: {args.model_dir}")
    print(f"X_train path: {x_train_path}")
    print(f"y_train path: {y_train_path}")
    print(f"X_test path: {x_test_path}")
    print(f"y_test path: {y_test_path}")

    # ----------------------------
    # 1) Load TRAIN + TEST datasets
    # ----------------------------
    X_train = pd.read_csv(x_train_path)
    y_train = pd.read_csv(y_train_path).values.ravel()

    X_test  = pd.read_csv(x_test_path)
    y_test  = pd.read_csv(y_test_path).values.ravel()

    print(f"Shapes: X_train={X_train.shape}, y_train={y_train.shape}, X_test={X_test.shape}, y_test={y_test.shape}")

    # ---------------------------------------------
    # 2) Train model and evaluate on TRAIN set only
    # ---------------------------------------------
    clf = RandomForestClassifier(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        random_state=args.random_state,
    )

    clf.fit(X_train, y_train)
    print("Model training completed.")

    y_pred_train = clf.predict(X_train)

    train_accuracy = accuracy_score(y_train, y_pred_train)
    print("\n=== TRAIN METRICS (evaluated on training predictions) ===")
    print(f"Train Accuracy: {train_accuracy:.4f}")
    print("Train Classification Report:")
    print(classification_report(y_train, y_pred_train))
    print("Train Confusion Matrix:")
    print(confusion_matrix(y_train, y_pred_train))
    print(f"Train Precision Score (weighted): {precision_score(y_train, y_pred_train, average='weighted'):.4f}")

    # ----------------------------
    # 3) Save the trained model
    # ----------------------------
    model_path = os.path.join(args.model_dir, "model.joblib")
    joblib.dump(clf, model_path)
    print(f"\nModel saved to {model_path}")

    # ----------------------------------------------------
    # 4) Load the saved model, then predict/evaluate on TEST
    # ----------------------------------------------------
    loaded_clf = joblib.load(model_path)
    print("Model loaded from disk for test evaluation.")

    y_pred_test = loaded_clf.predict(X_test)

    test_accuracy = accuracy_score(y_test, y_pred_test)
    print("\n=== TEST METRICS (using loaded model) ===")
    print(f"Test Accuracy: {test_accuracy:.4f}")
    print("Test Classification Report:")
    print(classification_report(y_test, y_pred_test))
    print("Test Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred_test))
    print(f"Test Precision Score (weighted): {precision_score(y_test, y_pred_test, average='weighted'):.4f}")
