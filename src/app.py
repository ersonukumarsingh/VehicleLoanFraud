import os
import pickle
import json
import numpy as np
import pandas as pd
# pyrefly: ignore [missing-import]
from flask import Flask, request, jsonify, render_template, send_from_directory

app = Flask(__name__, template_folder='templates', static_folder='static')

# Global variables for model pipeline and dataset
model_pipeline = None
scored_data = None

def load_resources():
    global model_pipeline, scored_data
    # Load model pipeline
    model_path = os.path.join('outputs', 'model.pkl')
    if os.path.exists(model_path):
        with open(model_path, 'rb') as f:
            model_pipeline = pickle.load(f)
        print("Model pipeline loaded successfully.")
    else:
        print("Warning: model.pkl not found. Run training script first.")
        
    # Load scored dataset
    data_path = os.path.join('outputs', 'scored_data.csv')
    if os.path.exists(data_path):
        scored_data = pd.read_csv(data_path)
        print("Scored dataset loaded successfully.")
    else:
        print("Warning: scored_data.csv not found. Run training script first.")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/api/stats', methods=['GET'])
def get_stats():
    global scored_data
    if scored_data is None:
        load_resources()
        if scored_data is None:
            return jsonify({'error': 'Scored dataset not available'}), 500
            
    # Key Stats
    total_loans = len(scored_data)
    overall_default_rate = float(scored_data['loan_default'].mean())
    total_disbursed = float(scored_data['disbursed_amount'].sum())
    
    # Calculate savings dynamic proxy:
    # Say we block all "Very High" risk loans that defaulted (prevented default losses)
    very_high_defaults = scored_data[(scored_data['risk_segment'] == 'Very High') & (scored_data['loan_default'] == 1)]
    predicted_savings = float(very_high_defaults['disbursed_amount'].sum())
    
    # Risk segment breakdown
    seg_groups = scored_data.groupby('risk_segment', observed=False)
    risk_breakdown = {}
    for name, group in seg_groups:
        risk_breakdown[name] = {
            'count': int(len(group)),
            'default_rate': float(group['loan_default'].mean()),
            'disbursed_amount': float(group['disbursed_amount'].sum())
        }
        
    # Disbursals over time (group by month from DisbursalDate)
    # DisbursalDate format is 'dd-mm-yy'
    scored_data['disbursal_dt'] = pd.to_datetime(scored_data['DisbursalDate'], format='%d-%m-%y')
    time_series = scored_data.groupby(scored_data['disbursal_dt'].dt.to_period('M')).agg(
        total_loans=('UniqueID', 'count'),
        defaults=('loan_default', 'sum'),
        disbursed=('disbursed_amount', 'sum')
    )
    time_series.index = time_series.index.astype(str)
    time_data = time_series.reset_index().to_dict(orient='records')
    
    # State-wise defaults
    state_series = scored_data.groupby('State_ID').agg(
        count=('UniqueID', 'count'),
        default_rate=('loan_default', 'mean'),
        disbursed=('disbursed_amount', 'sum')
    ).reset_index()
    state_data = state_series.to_dict(orient='records')
    
    # Branch risk clusters (Top 5 branches by default rate with minimum 100 loans)
    branch_series = scored_data.groupby('branch_id').agg(
        count=('UniqueID', 'count'),
        default_rate=('loan_default', 'mean')
    )
    top_risk_branches = branch_series[branch_series['count'] >= 50].sort_values(by='default_rate', ascending=False).head(5).reset_index().to_dict(orient='records')

    # Employment Type risk
    emp_series = scored_data.groupby('Employment.Type', observed=False).agg(
        count=('UniqueID', 'count'),
        default_rate=('loan_default', 'mean')
    ).reset_index().to_dict(orient='records')

    # Subprime and high risk checklist (first 10 records of very high risk)
    high_risk_list = scored_data[scored_data['risk_segment'] == 'Very High'].head(10)[[
        'UniqueID', 'disbursed_amount', 'asset_cost', 'ltv', 'PERFORM_CNS.SCORE', 'Employment.Type', 'risk_score'
    ]].to_dict(orient='records')

    return jsonify({
        'total_loans': total_loans,
        'overall_default_rate': overall_default_rate,
        'total_disbursed': total_disbursed,
        'predicted_savings': predicted_savings,
        'risk_breakdown': risk_breakdown,
        'time_data': time_data,
        'state_data': state_data,
        'top_risk_branches': top_risk_branches,
        'emp_data': emp_series,
        'high_risk_list': high_risk_list
    })

@app.route('/api/metrics', methods=['GET'])
def get_metrics():
    metrics_path = os.path.join('outputs', 'model_metrics.json')
    if os.path.exists(metrics_path):
        with open(metrics_path, 'r') as f:
            metrics = json.load(f)
        return jsonify(metrics)
    return jsonify({'error': 'Metrics file not found'}), 404

@app.route('/api/feature_importance', methods=['GET'])
def get_feature_importance():
    fi_path = os.path.join('outputs', 'feature_importances.json')
    if os.path.exists(fi_path):
        with open(fi_path, 'r') as f:
            fi = json.load(f)
        return jsonify(fi[:15]) # Return top 15 features
    return jsonify({'error': 'Feature importance file not found'}), 404

@app.route('/api/predict', methods=['POST'])
def predict():
    global model_pipeline
    if model_pipeline is None:
        load_resources()
        if model_pipeline is None:
            return jsonify({'error': 'Model pipeline not loaded'}), 500
            
    try:
        data = request.json
        
        # Build raw single row dictionary
        raw_input = {
            'disbursed_amount': float(data.get('disbursed_amount', 60000)),
            'asset_cost': float(data.get('asset_cost', 80000)),
            'ltv': float(data.get('ltv', 75.0)),
            'PERFORM_CNS.SCORE': int(data.get('cns_score', 600)),
            'PRI.NO.OF.ACCTS': int(data.get('pri_no_of_accts', 2)),
            'PRI.ACTIVE.ACCTS': int(data.get('pri_active_accts', 1)),
            'PRI.OVERDUE.ACCTS': int(data.get('pri_overdue_accts', 0)),
            'PRI.CURRENT.BALANCE': float(data.get('pri_current_balance', 20000)),
            'PRI.SANCTIONED.AMOUNT': float(data.get('pri_sanctioned_amount', 40000)),
            'PRI.DISBURSED.AMOUNT': float(data.get('pri_disbursed_amount', 40000)),
            'PRIMARY.INSTAL.AMT': float(data.get('primary_instal_amt', 2000)),
            'SEC.NO.OF.ACCTS': 0,
            'SEC.ACTIVE.ACCTS': 0,
            'SEC.OVERDUE.ACCTS': 0,
            'SEC.CURRENT.BALANCE': 0.0,
            'SEC.SANCTIONED.AMOUNT': 0.0,
            'SEC.DISBURSED.AMOUNT': 0.0,
            'SEC.INSTAL.AMT': 0.0,
            'NEW.ACCTS.IN.LAST.SIX.MONTHS': int(data.get('new_accts_6m', 0)),
            'DELINQUENT.ACCTS.IN.LAST.SIX.MONTHS': int(data.get('delinquent_accts_6m', 0)),
            'NO.OF_INQUIRIES': int(data.get('no_of_inquiries', 0)),
            'Aadhar_flag': int(data.get('aadhar_flag', 1)),
            'PAN_flag': int(data.get('pan_flag', 0)),
            'VoterID_flag': int(data.get('voterid_flag', 0)),
            'Driving_flag': int(data.get('driving_flag', 0)),
            'Passport_flag': int(data.get('passport_flag', 0)),
            'Date.of.Birth': data.get('dob', '15-06-1990'),
            'DisbursalDate': '20-10-2018', # reference date
            'Employment.Type': data.get('employment_type', 'Salaried'),
            'State_ID': int(data.get('state_id', 1)),
            'CREDIT.HISTORY': f"{data.get('credit_history_yrs', 2)}yrs 0mon",
            'AVERAGE.ACCT.AGE': f"{data.get('avg_acct_age_yrs', 1)}yrs 6mon"
        }
        
        # Convert to DataFrame
        row_df = pd.DataFrame([raw_input])
        
        # Extract features using same logic as trainer
        from train_models import preprocess_df
        scaler = model_pipeline['scaler']
        col_order = model_pipeline['col_order']
        model = model_pipeline['model']
        
        X_row, _, _ = preprocess_df(row_df, is_train=False, scaler=scaler, col_order=col_order)
        
        # Predict probability
        prob = float(model.predict_proba(X_row)[0, 1])
        
        # Segment risk
        # Map probability ranges to risk segments
        if prob <= 0.12:
            segment = "Low"
        elif prob <= 0.28:
            segment = "Medium"
        elif prob <= 0.52:
            segment = "High"
        else:
            segment = "Very High"
            
        # Explanations / Reasons for the risk
        reasons = []
        if raw_input['ltv'] > 82:
            reasons.append("High Loan-to-Value (LTV) ratio limits borrower's equity stake.")
        if raw_input['PERFORM_CNS.SCORE'] < 500:
            reasons.append("Subprime/Poor credit bureau score history indicates repayment risk.")
        elif raw_input['PERFORM_CNS.SCORE'] == 0:
            reasons.append("No credit bureau history available, increasing credit uncertainty.")
        if raw_input['PRI.OVERDUE.ACCTS'] > 0:
            reasons.append(f"Loanee has {raw_input['PRI.OVERDUE.ACCTS']} active overdue/delinquent accounts.")
        if raw_input['NO.OF_INQUIRIES'] >= 2:
            reasons.append(f"Multiple recent credit inquiries ({raw_input['NO.OF_INQUIRIES']}) suggest credit-hungry behavior.")
        if raw_input['disbursed_amount'] > 120000 and raw_input['PERFORM_CNS.SCORE'] < 600:
            reasons.append("Large loan size combined with average/low credit score.")
            
        if not reasons:
            reasons.append("Positive credit scores, healthy equity downpayment, and zero active delinquencies.")

        return jsonify({
            'risk_score': prob,
            'risk_segment': segment,
            'reasons': reasons
        })
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    load_resources()
    app.run(host='0.0.0.0', port=5000, debug=True)
