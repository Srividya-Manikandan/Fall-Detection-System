import pandas as pd
from sklearn.preprocessing import StandardScaler

# Paths to merged feature CSVs
TRAIN_PATH = "data/features/all_features_train.csv"
VAL_PATH   = "data/features/all_features_val.csv"
TEST_PATH  = "data/features/all_features_test.csv"

def load_data():
    """
    Loads train, val, and test CSVs.
    Splits into X (features) and y (labels).
    Applies StandardScaler using training data only.
    
    Returns:
        X_train_scaled, X_val_scaled, X_test_scaled,
        y_train, y_val, y_test
    """
    # Load CSVs
    train = pd.read_csv(TRAIN_PATH)
    val   = pd.read_csv(VAL_PATH)
    test  = pd.read_csv(TEST_PATH)

    # Drop non-feature columns
    feature_cols = [c for c in train.columns if c not in ["image", "label"]]

    # Split features and labels
    X_train = train[feature_cols]
    y_train = train["label"]

    X_val = val[feature_cols]
    y_val = val["label"]

    X_test = test[feature_cols]
    y_test = test["label"]

    # Standardize features (fit on train only)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled   = scaler.transform(X_val)
    X_test_scaled  = scaler.transform(X_test)

    # Save the scaler for inference
    import joblib
    import os
    os.makedirs('models', exist_ok=True)
    joblib.dump(scaler, 'models/scaler.pkl')

    return (
        X_train_scaled, 
        X_val_scaled, 
        X_test_scaled,
        y_train, 
        y_val, 
        y_test
    )
