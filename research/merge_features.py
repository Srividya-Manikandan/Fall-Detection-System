import os
import pandas as pd

# Paths
DATA_DIR = "data/features"

# Feature CSVs
FEATURE_FILES = {
    "train": [
        "body_features_train.csv",
        "knee_train.csv",
        "torso_angles_train.csv",
        "head_hip_train.csv",
        "elbow_angles_train.csv",
    ],
    "val": [
        "body_features_val.csv",
        "knee_val.csv",
        "torso_angles_val.csv",
        "head_hip_val.csv",
        "elbow_angles_val.csv",
    ],
    "test": [
        "body_features_test.csv",
        "knee_test.csv",
        "torso_angles_test.csv",
        "head_hip_test.csv",
        "elbow_angles_test.csv",
    ],
}

def merge_features(split):
    """
    Merge all feature CSVs for a given split (train/val/test).
    Assumes each CSV already has 'image' and 'label'.
    """
    dfs = []
    for fname in FEATURE_FILES[split]:
        path = os.path.join(DATA_DIR, fname)
        df = pd.read_csv(path)
        dfs.append(df)

    merged = dfs[0]  # start with body features

    for df in dfs[1:]:
        if "label" in df.columns:   # drop duplicate label columns
            df = df.drop(columns=["label"])
        merged = pd.merge(merged, df, on="image", how="inner")

    return merged

if __name__ == "__main__":
    for split in ["train", "val", "test"]:   # <-- Added test
        merged = merge_features(split)
        out_path = os.path.join(DATA_DIR, f"all_features_{split}.csv")
        merged.to_csv(out_path, index=False)
        print(f"[✔] Saved {out_path} with {len(merged)} rows")
