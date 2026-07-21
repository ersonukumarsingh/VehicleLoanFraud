import os
import pickle
import json
import numpy as np
import pandas as pd
from datetime import datetime
from sklearn.model_selection import RandomizedSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from xgboost import XGBClassifier

# Helper to parse string durations (e.g., "1yrs 11mon" -> 23 months)
def parse_duration(val):
    if pd.isna(val) or not isinstance(val, str):
        return 0
    parts = val.split()
    years = 0
    months = 0
    for p in parts:
        if 'yrs' in p:
            try:
                years = int(p.replace('yrs', ''))
            except ValueError:
                pass
        elif 'mon' in p:
            try:
                months = int(p.replace('mon', ''))
            except ValueError:
                pass
    return years * 12 + months

def parse_date(date_str, format_str="%d-%m-%y"):
    if pd.isna(date_str) or not isinstance(date_str, str):
        return None
    try:
        dt = datetime.strptime(date_str, format_str)
        # Handle 2-digit year interpretation (e.g. "89" can be parsed as 2089 instead of 1989)
        if dt.year > 2026:
            dt = dt.replace(year=dt.year - 100)
        return dt
    except ValueError:
        return None

def preprocess_df(df, is_train=True, scaler=None, col_order=None):
    df_copy = df.copy()
    
    # 1. Handle dates
    dob = df_copy['Date.of.Birth'].apply(lambda x: parse_date(x))
    disbursal = df_copy['DisbursalDate'].apply(lambda x: parse_date(x))
    
    # Calculate age at disbursal (handling cases where dob or disbursal might fail)
    df_copy['age_at_disbursal'] = dob.combine(disbursal, lambda d1, d2: (d2 - d1).days // 365 if d1 and d2 else 35)
    
    # 2. Parse durations
    df_copy['credit_history_months'] = df_copy['CREDIT.HISTORY'].apply(parse_duration)
    df_copy['average_acct_age_months'] = df_copy['AVERAGE.ACCT.AGE'].apply(parse_duration)
    
    # 3. Categoricals Imputation
    df_copy['Employment.Type'] = df_copy['Employment.Type'].fillna('Unknown')
    
    # 4. Feature Engineering
    df_copy['asset_cost_vs_disbursed_gap'] = df_copy['asset_cost'] - df_copy['disbursed_amount']
    df_copy['bureau_score_missing_flag'] = (df_copy['PERFORM_CNS.SCORE'] == 0).astype(int)
    df_copy['overdue_ratio'] = df_copy['PRI.OVERDUE.ACCTS'] / (df_copy['PRI.ACTIVE.ACCTS'] + 1)
    df_copy['inquiry_ratio'] = df_copy['NO.OF_INQUIRIES'] / (df_copy['PRI.NO.OF.ACCTS'] + 1)
    df_copy['total_instal_amt'] = df_copy['PRIMARY.INSTAL.AMT'] + df_copy['SEC.INSTAL.AMT']
    
    # 5. Select numerical features
    num_cols = [
        'disbursed_amount', 'asset_cost', 'ltv', 'PERFORM_CNS.SCORE', 
        'PRI.NO.OF.ACCTS', 'PRI.ACTIVE.ACCTS', 'PRI.OVERDUE.ACCTS', 'PRI.CURRENT.BALANCE', 
        'PRI.SANCTIONED.AMOUNT', 'PRI.DISBURSED.AMOUNT', 'PRIMARY.INSTAL.AMT',
        'NEW.ACCTS.IN.LAST.SIX.MONTHS', 'DELINQUENT.ACCTS.IN.LAST.SIX.MONTHS', 
        'NO.OF_INQUIRIES', 'age_at_disbursal', 'credit_history_months', 
        'average_acct_age_months', 'asset_cost_vs_disbursed_gap', 
        'overdue_ratio', 'inquiry_ratio', 'total_instal_amt'
    ]
    
    # Select flag features
    flag_cols = [
        'Aadhar_flag', 'PAN_flag', 'VoterID_flag', 'Driving_flag', 'Passport_flag'
    ]
    
    # One-hot encode categorical features (Employment.Type, State_ID)
    df_encoded = pd.get_dummies(df_copy, columns=['Employment.Type', 'State_ID'], drop_first=True)
    
    # Columns to keep for model
    all_model_features = [col for col in df_encoded.columns if col in num_cols or col in flag_cols or col.startswith('Employment.Type_') or col.startswith('State_ID_')]
    
    # Ensure consistent column structure
    if not is_train:
        # Align columns of test set with train set
        missing_cols = set(col_order) - set(df_encoded.columns)
        for col in missing_cols:
            df_encoded[col] = 0
        df_encoded = df_encoded[col_order]
    else:
        col_order = all_model_features
        df_encoded = df_encoded[all_model_features]
        
    X = df_encoded.copy()
    
    # Scale numerical values
    X_num = X[num_cols].values
    if is_train:
        scaler = StandardScaler()
        X_num_scaled = scaler.fit_transform(X_num)
    else:
        X_num_scaled = scaler.transform(X_num)
        
    X[num_cols] = X_num_scaled
    
    return X, scaler, col_order

def main():
    print("Loading data...")
    train_df = pd.read_csv("data/train.csv")
    test_df = pd.read_csv("data/test.csv")
    
    y_train = train_df['loan_default']
    y_test = test_df['loan_default']
    
    print("Preprocessing training and testing data...")
    X_train, scaler, col_order = preprocess_df(train_df, is_train=True)
    X_test, _, _ = preprocess_df(test_df, is_train=False, scaler=scaler, col_order=col_order)
    
    print(f"Features dimension: {X_train.shape[1]}")
    
    # Create outputs folder
    os.makedirs("outputs", exist_ok=True)
    
    metrics_summary = {}
    
    # 1. Baseline: Logistic Regression
    print("Training Logistic Regression...")
    logreg = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
    logreg.fit(X_train, y_train)
    
    lr_preds = logreg.predict(X_test)
    lr_probs = logreg.predict_proba(X_test)[:, 1]
    
    # 2. Random Forest
    print("Training Random Forest...")
    rf = RandomForestClassifier(n_estimators=100, max_depth=8, class_weight='balanced', random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    
    rf_preds = rf.predict(X_test)
    rf_probs = rf.predict_proba(X_test)[:, 1]
    
    # 3. XGBoost
    print("Training XGBoost...")
    # Calculate pos weight for class imbalance
    scale_pos = (len(y_train) - sum(y_train)) / sum(y_train)
    
    xgb = XGBClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos,
        eval_metric='auc',
        random_state=42,
        n_jobs=-1
    )
    xgb.fit(X_train, y_train)
    
    xgb_preds = xgb.predict(X_test)
    xgb_probs = xgb.predict_proba(X_test)[:, 1]
    
    # Compute metrics function
    def get_metrics(y_true, preds, probs):
        cm = confusion_matrix(y_true, preds)
        return {
            'accuracy': float(accuracy_score(y_true, preds)),
            'precision': float(precision_score(y_true, preds)),
            'recall': float(recall_score(y_true, preds)),
            'f1': float(f1_score(y_true, preds)),
            'auc': float(roc_auc_score(y_true, probs)),
            'confusion_matrix': [[int(val) for val in row] for row in cm]
        }
    
    metrics_summary['LogReg'] = get_metrics(y_test, lr_preds, lr_probs)
    metrics_summary['RandomForest'] = get_metrics(y_test, rf_preds, rf_probs)
    metrics_summary['XGBoost'] = get_metrics(y_test, xgb_preds, xgb_probs)
    
    print("\n--- Model Performance Comparison ---")
    for model_name, metrics in metrics_summary.items():
        print(f"{model_name} -> Accuracy: {metrics['accuracy']:.4f}, AUC-ROC: {metrics['auc']:.4f}, Recall: {metrics['recall']:.4f}")
        
    # Hyperparameter tuning for XGBoost (RandomizedSearch demo - keeping it light for execution speed)
    print("\nTuning XGBoost hyperparameters (RandomizedSearchCV)...")
    param_grid = {
        'max_depth': [4, 6],
        'learning_rate': [0.03, 0.1],
        'n_estimators': [150, 300]
    }
    xgb_tune = XGBClassifier(scale_pos_weight=scale_pos, eval_metric='auc', random_state=42, n_jobs=-1)
    search = RandomizedSearchCV(xgb_tune, param_grid, n_iter=4, scoring='roc_auc', cv=3, random_state=42, n_jobs=-1)
    search.fit(X_train, y_train)
    best_xgb = search.best_estimator_
    
    best_xgb_preds = best_xgb.predict(X_test)
    best_xgb_probs = best_xgb.predict_proba(X_test)[:, 1]
    metrics_summary['XGBoost_Tuned'] = get_metrics(y_test, best_xgb_preds, best_xgb_probs)
    print(f"XGBoost Tuned -> Accuracy: {metrics_summary['XGBoost_Tuned']['accuracy']:.4f}, AUC-ROC: {metrics_summary['XGBoost_Tuned']['auc']:.4f}, Recall: {metrics_summary['XGBoost_Tuned']['recall']:.4f}")
    
    # Save Model metrics
    with open("outputs/model_metrics.json", "w") as f:
        json.dump(metrics_summary, f, indent=4)
        
    # Get feature importances from XGBoost
    importances = best_xgb.feature_importances_
    feat_names = X_train.columns.tolist()
    feat_importances = sorted(zip(feat_names, [float(x) for x in importances]), key=lambda x: x[1], reverse=True)
    
    with open("outputs/feature_importances.json", "w") as f:
        json.dump(feat_importances, f, indent=4)
        
    # Save XGBoost Model & Pipeline objects
    print("\nSaving best model and pipeline to outputs/model.pkl...")
    pipeline = {
        'model': best_xgb,
        'scaler': scaler,
        'col_order': col_order
    }
    with open("outputs/model.pkl", "wb") as f:
        pickle.dump(pipeline, f)
        
    # Score the entire dataset (Train + Test combined)
    print("Scoring full dataset for dashboard display...")
    full_df = pd.concat([train_df, test_df], ignore_index=True)
    X_full, _, _ = preprocess_df(full_df, is_train=False, scaler=scaler, col_order=col_order)
    
    risk_scores = best_xgb.predict_proba(X_full)[:, 1]
    full_df['risk_score'] = risk_scores
    
    # Segment risk
    full_df['risk_segment'] = pd.qcut(risk_scores, 4, labels=['Low', 'Medium', 'High', 'Very High'])
    
    # Save scored dataset
    full_df.to_csv("outputs/scored_data.csv", index=False)
    print("Scored dataset saved to outputs/scored_data.csv")
    print("Model pipeline training execution completed successfully.")

if __name__ == "__main__":
    main()
