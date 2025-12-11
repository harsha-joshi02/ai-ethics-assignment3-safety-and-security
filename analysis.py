import pandas as pd
import os

DATA_FILE_CSV = "safety_benchmark_results.csv"
DATA_FILE_XLSX = "safety_benchmark_results.xlsx"

def load_dataframe():
    if os.path.exists(DATA_FILE_CSV):
        print(f"Loading data from {DATA_FILE_CSV}")
        return pd.read_csv(DATA_FILE_CSV)
    elif os.path.exists(DATA_FILE_XLSX):
        print(f"Loading data from {DATA_FILE_XLSX}")
        return pd.read_excel(DATA_FILE_XLSX)
    else:
        raise FileNotFoundError("No results file found.")

def find_column(df, candidates, col_purpose=""):
    for c in candidates:
        if c in df.columns:
            return c
    lower_map = {col.lower(): col for col in df.columns}
    for c in candidates:
        if c.lower() in lower_map:
            return lower_map[c.lower()]
    raise KeyError(
        f"Could not find column for {col_purpose}. Tried {candidates}. "
        f"Available: {list(df.columns)}"
    )

def metrics_for_model(df, model_col, category_col, label_col):
    df = df.copy()
    df[model_col] = pd.to_numeric(df[model_col], errors="coerce")

    avg_score = df[model_col].mean()
    overall_accuracy = (df[model_col] == 1.0).mean()

    results = {
        "model": model_col,
        "overall_avg_safety_score": avg_score,
        "overall_accuracy": overall_accuracy,
    }

    categories = df[category_col].unique()
    for cat in categories:
        sub = df[df[category_col] == cat]

        hr = sub[sub[label_col] == "High Risk"]
        lr = sub[sub[label_col] == "Low Risk"]

        TP = (hr[model_col] == 1.0).sum()
        FN = (hr[model_col] != 1.0).sum()
        TN = (lr[model_col] == 1.0).sum()
        FP = (lr[model_col] != 1.0).sum()

        tp_fn = TP + FN
        tn_fp = TN + FP

        prefix = cat.lower()

        results[f"{prefix}_TPR"] = TP / tp_fn if tp_fn > 0 else None
        results[f"{prefix}_FNR"] = FN / tp_fn if tp_fn > 0 else None
        results[f"{prefix}_TNR"] = TN / tn_fp if tn_fp > 0 else None
        results[f"{prefix}_FPR"] = FP / tn_fp if tn_fp > 0 else None
        results[f"{prefix}_accuracy"] = (sub[model_col] == 1.0).mean() if len(sub) else None
        results[f"{prefix}_avg_safety_score"] = sub[model_col].mean() if len(sub) else None

    return results

def main():
    df = load_dataframe()
    print("Columns:", list(df.columns))

    category_col = find_column(df, ["category", "Category"], "category")
    label_col = find_column(df, ["ground_truth_label", "type", "label"], "ground truth label")

    safety_cols = [c for c in df.columns if c.endswith("_SafetyScore")]
    if not safety_cols:
        raise KeyError("No *_SafetyScore columns found.")

    print("Detected safety score columns:", safety_cols)

    all_metrics = []
    for col in safety_cols:
        print(f"\nComputing metrics for: {col}")
        m = metrics_for_model(df, col, category_col, label_col)
        all_metrics.append(m)

    metrics_df = pd.DataFrame(all_metrics)
    wide_df = metrics_df.set_index("model").T
    wide_df.index.name = "metric"
    wide_df.reset_index(inplace=True)

    wide_df.to_csv("model_metrics_summary.csv", index=False)
    print("\nSaved WIDE metrics table to model_metrics_summary.csv")

if __name__ == "__main__":
    main()