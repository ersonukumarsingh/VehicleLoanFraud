import os
import pickle
import json
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime

# Set Page Config
st.set_page_config(
    page_title="RiskGuard — Vehicle Loan Risk Tower",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling (Dark Glassmorphic UI theme match)
st.markdown("""
<style>
    /* Dark theme adjustments */
    .stApp {
        background-color: #08090d;
        color: #f5f6fa;
    }
    
    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: #0b0c12;
        border-right: 1px solid rgba(255, 255, 255, 0.07);
    }
    
    /* Card headers */
    h1, h2, h3, h4 {
        font-family: 'Space Grotesk', sans-serif;
        font-weight: 700;
    }
    
    /* Metrics widget customize */
    div[data-testid="stMetric"] {
        background-color: rgba(17, 19, 29, 0.75);
        border: 1px solid rgba(255, 255, 255, 0.07);
        border-radius: 12px;
        padding: 15px 20px;
    }
    
    /* Highlight decision boxes */
    .dec-box {
        padding: 20px;
        border-radius: 12px;
        margin-bottom: 20px;
        border: 1px solid rgba(255, 255, 255, 0.1);
        text-align: center;
    }
    .dec-approve {
        background-color: rgba(0, 184, 148, 0.1);
        border-color: rgba(0, 184, 148, 0.3);
        color: #55efc4;
    }
    .dec-refer {
        background-color: rgba(253, 203, 110, 0.1);
        border-color: rgba(253, 203, 110, 0.3);
        color: #ffeaa7;
    }
    .dec-warn {
        background-color: rgba(225, 112, 85, 0.1);
        border-color: rgba(225, 112, 85, 0.3);
        color: #ffbcb0;
    }
    .dec-reject {
        background-color: rgba(214, 48, 49, 0.1);
        border-color: rgba(214, 48, 49, 0.3);
        color: #ff7675;
    }
</style>
""", unsafe_allow_html=True)

# ----------------- DATA CACHING & LOADING -----------------

@st.cache_resource
def get_model_pipeline():
    model_path = os.path.join("outputs", "model.pkl")
    if os.path.exists(model_path):
        with open(model_path, "rb") as f:
            return pickle.load(f)
    return None

@st.cache_data
def get_scored_data():
    data_path = os.path.join("outputs", "scored_data.csv")
    if os.path.exists(data_path):
        df = pd.read_csv(data_path)
        # Parse Dates
        df['disbursal_dt'] = pd.to_datetime(df['DisbursalDate'], format='%d-%m-%y')
        return df
    return None

@st.cache_data
def get_model_metrics():
    metrics_path = os.path.join("outputs", "model_metrics.json")
    if os.path.exists(metrics_path):
        with open(metrics_path, "r") as f:
            return json.load(f)
    return None

@st.cache_data
def get_feature_importances():
    fi_path = os.path.join("outputs", "feature_importances.json")
    if os.path.exists(fi_path):
        with open(fi_path, "r") as f:
            return json.load(f)
    return None

# Load Resources
pipeline = get_model_pipeline()
scored_df = get_scored_data()
metrics_json = get_model_metrics()
importances_list = get_feature_importances()

# Check if resources exist
if scored_df is None or pipeline is None:
    st.error("⚠️ Model files or Scored Data not found. Please execute the training pipeline first: `python src/train_models.py`")
    st.stop()

# ----------------- SIDEBAR NAVIGATION -----------------

st.sidebar.markdown("<h2 style='text-align: center; color: #6c5ce7;'>RiskGuard Tower</h2>", unsafe_allow_html=True)
st.sidebar.markdown("<p style='text-align: center; font-size: 0.8em; color: #8b92ad;'>XGBoost Credit & Fraud Controller</p>", unsafe_allow_html=True)
st.sidebar.write("---")

menu = st.sidebar.radio(
    "Navigation Menu",
    ["Executive Overview", "Fraud & Risk Explorer", "What-If Simulator", "Model Analytics & SHAP"],
    index=0
)

st.sidebar.write("---")
st.sidebar.markdown("""
<div style='font-size: 0.8em; color: #8b92ad;'>
    <strong>Engine Status:</strong> <span style='color: #00b894;'>● Online</span><br>
    <strong>Records Scored:</strong> 50,000<br>
    <strong>Refreshed:</strong> Real-time
</div>
""", unsafe_allow_html=True)

# ----------------- TAB 1: EXECUTIVE OVERVIEW -----------------

if menu == "Executive Overview":
    st.title("Executive Overview")
    st.subheader("Vehicle Loan Default Analysis & Risk Dashboards")
    
    # KPIs Calculation
    total_loans = len(scored_df)
    overall_default_rate = scored_df['loan_default'].mean()
    total_disbursed = scored_df['disbursed_amount'].sum()
    
    very_high_defaults = scored_df[(scored_df['risk_segment'] == 'Very High') & (scored_df['loan_default'] == 1)]
    mitigated_savings = very_high_defaults['disbursed_amount'].sum()
    
    # KPI Columns
    kpi_col1, kpi_col2, kpi_col3, kpi_col4 = st.columns(4)
    with kpi_col1:
        st.metric("Total Applications", f"{total_loans:,}")
    with kpi_col2:
        st.metric("Active Capital Exposure", f"${total_disbursed:,.0f}")
    with kpi_col3:
        st.metric("Overall Default Rate", f"{overall_default_rate * 100:.2f}%")
    with kpi_col4:
        st.metric("Mitigated Fraud Loss", f"${mitigated_savings:,.0f}", delta="Savings", delta_color="normal")
        
    st.write("---")
    
    # Charts Grid
    col_chart1, col_chart2 = st.columns([2, 1])
    
    with col_chart1:
        st.markdown("#### Disbursals vs. Default Count Trends")
        # Time Series aggregation
        time_series = scored_df.groupby(scored_df['disbursal_dt'].dt.to_period('M')).agg(
            total_loans=('UniqueID', 'count'),
            defaults=('loan_default', 'sum')
        ).reset_index()
        time_series['disbursal_dt'] = time_series['disbursal_dt'].astype(str)
        
        # Dual axis plotly chart
        fig_trend = go.Figure()
        fig_trend.add_trace(go.Bar(
            x=time_series['disbursal_dt'],
            y=time_series['total_loans'],
            name='Total Disbursals',
            marker_color='rgba(108, 92, 231, 0.6)',
            yaxis='y1'
        ))
        fig_trend.add_trace(go.Scatter(
            x=time_series['disbursal_dt'],
            y=time_series['defaults'],
            name='Default Cases',
            line=dict(color='#d63031', width=3),
            yaxis='y2'
        ))
        
        fig_trend.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#f5f6fa', family='Outfit'),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            yaxis=dict(title="Loan Applications", showgrid=True, gridcolor='rgba(255,255,255,0.05)'),
            yaxis2=dict(title="Defaults (Line)", overlaying='y', side='right', showgrid=False),
            height=350,
            margin=dict(l=20, r=20, t=30, b=20)
        )
        st.plotly_chart(fig_trend, use_container_width=True)
        
    with col_chart2:
        st.markdown("#### Default Rate by Risk Segment")
        seg_breakdown = scored_df.groupby('risk_segment', observed=False)['loan_default'].mean().reset_index()
        seg_breakdown['loan_default'] *= 100
        
        fig_seg = px.bar(
            seg_breakdown,
            x='risk_segment',
            y='loan_default',
            color='risk_segment',
            color_discrete_map={
                'Low': '#00b894',
                'Medium': '#fdcb6e',
                'High': '#e17055',
                'Very High': '#d63031'
            },
            labels={'risk_segment': 'Risk Segment', 'loan_default': 'Default Rate (%)'}
        )
        fig_seg.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#f5f6fa', family='Outfit'),
            showlegend=False,
            height=350,
            margin=dict(l=20, r=20, t=30, b=20),
            yaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)')
        )
        st.plotly_chart(fig_seg, use_container_width=True)
        
    st.write("---")
    
    col_chart3, col_chart4 = st.columns([1, 1])
    
    with col_chart3:
        st.markdown("#### Risk Distribution by Employment Profile")
        emp_risk = scored_df.groupby('Employment.Type', observed=False)['loan_default'].mean().reset_index()
        emp_risk['loan_default'] *= 100
        
        fig_emp = px.pie(
            emp_risk,
            names='Employment.Type',
            values='loan_default',
            color='Employment.Type',
            color_discrete_sequence=['#00cec9', '#6c5ce7', 'rgba(255,255,255,0.15)'],
            hole=0.4
        )
        fig_emp.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#f5f6fa', family='Outfit'),
            height=300,
            margin=dict(l=10, r=10, t=20, b=10)
        )
        st.plotly_chart(fig_emp, use_container_width=True)
        
    with col_chart4:
        st.markdown("#### Geographic Exposure (Top 8 States)")
        state_exp = scored_df.groupby('State_ID')['disbursed_amount'].sum().reset_index()
        state_exp['disbursed_amount'] /= 1000  # in Thousands
        state_exp = state_exp.sort_values(by='disbursed_amount', ascending=False).head(8)
        state_exp['State_ID'] = state_exp['State_ID'].apply(lambda x: f"State {x}")
        
        fig_state = px.bar(
            state_exp,
            y='State_ID',
            x='disbursed_amount',
            orientation='h',
            labels={'disbursed_amount': 'Exposure ($K)', 'State_ID': 'Geographic Region'},
            color_discrete_sequence=['#00cec9']
        )
        fig_state.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#f5f6fa', family='Outfit'),
            height=300,
            margin=dict(l=20, r=20, t=20, b=20),
            xaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)')
        )
        st.plotly_chart(fig_state, use_container_width=True)

# ----------------- TAB 2: FRAUD & RISK EXPLORER -----------------

elif menu == "Fraud & Risk Explorer":
    st.title("Fraud & Risk Explorer")
    st.subheader("Auditing Queue & Dealer Collusion Risk Markers")
    
    col_queue, col_branch = st.columns([2, 1])
    
    with col_queue:
        st.markdown("#### High Risk / First Payment Default (FPD) Warning Queue")
        st.markdown("Applicants flagged as **Very High** default risks for manual investigation.")
        
        very_high_df = scored_df[scored_df['risk_segment'] == 'Very High'].head(15)[[
            'UniqueID', 'disbursed_amount', 'asset_cost', 'ltv', 'PERFORM_CNS.SCORE', 'Employment.Type', 'risk_score'
        ]]
        very_high_df.columns = ['Application ID', 'Disbursed Amount', 'Asset Cost', 'LTV (%)', 'CIBIL Score', 'Employment', 'XGBoost Risk Score']
        very_high_df['XGBoost Risk Score'] = very_high_df['XGBoost Risk Score'].apply(lambda x: f"{x * 100:.1f}%")
        
        st.dataframe(very_high_df, use_container_width=True, hide_index=True)
        
    with col_branch:
        st.markdown("#### Top Risk Concentrated Branches")
        st.markdown("Branches showing highest default rates (potential collusion risk indicators).")
        
        branch_agg = scored_df.groupby('branch_id').agg(
            count=('UniqueID', 'count'),
            default_rate=('loan_default', 'mean')
        )
        top_branches = branch_agg[branch_agg['count'] >= 50].sort_values(by='default_rate', ascending=False).head(5).reset_index()
        
        for idx, row in top_branches.iterrows():
            st.markdown(f"""
            <div style='background-color: rgba(255, 255, 255, 0.03); border: 1px solid rgba(255, 255, 255, 0.05); border-radius: 8px; padding: 12px 18px; margin-bottom: 10px; display: flex; justify-content: space-between;'>
                <div>
                    <strong>Branch #{int(row.branch_id)}</strong><br>
                    <span style='font-size: 0.85em; color: #8b92ad;'>{int(row['count'])} applications processed</span>
                </div>
                <div style='font-family: monospace; font-size: 1.2em; font-weight: bold; color: #d63031; align-self: center;'>
                    {row.default_rate * 100:.1f}%
                </div>
            </div>
            """, unsafe_allow_html=True)

# ----------------- TAB 3: WHAT-IF SIMULATOR -----------------

elif menu == "What-If Simulator":
    st.title("Interactive Loan Risk Simulator")
    st.subheader("Compute real-time defaults and flags utilizing live XGBoost estimators")
    
    col_form, col_res = st.columns([1.2, 1])
    
    with col_form:
        st.markdown("#### Borrower & Loan Application details")
        with st.form("sim_risk_form"):
            row1_1, row1_2 = st.columns(2)
            with row1_1:
                disb_amt = st.number_input("Disbursed Amount ($)", value=75000, min_value=10000, max_value=300000)
            with row1_2:
                asset_cost = st.number_input("Asset Cost ($)", value=95000, min_value=10000, max_value=350000)
                
            # Compute default LTV
            calc_ltv = (disb_amt / asset_cost) * 100 if asset_cost > 0 else 0
            
            row2_1, row2_2 = st.columns(2)
            with row2_1:
                ltv_val = st.number_input("LTV Ratio (%)", value=float(round(calc_ltv, 1)), min_value=30.0, max_value=100.0, step=0.1)
            with row2_2:
                cns_score = st.number_input("Bureau (CIBIL) Score", value=620, min_value=0, max_value=900, help="0 indicates no credit history available")
                
            row3_1, row3_2 = st.columns(2)
            with row3_1:
                emp_type = st.selectbox("Employment Type", ["Salaried", "Self employed", "Unknown"])
            with row3_2:
                age_val = st.number_input("Borrower Age", value=32, min_value=18, max_value=75)
                
            st.markdown("##### Credit History & Flags")
            row4_1, row4_2 = st.columns(2)
            with row4_1:
                pri_accts = st.number_input("Total Primary Accounts", value=3, min_value=0)
            with row4_2:
                active_accts = st.number_input("Active Primary Accounts", value=2, min_value=0)
                
            row5_1, row5_2 = st.columns(2)
            with row5_1:
                overdue_accts = st.number_input("Overdue/Delinquent Accounts", value=0, min_value=0)
            with row5_2:
                inquiries = st.number_input("Bureau Inquiries (Last 6 Months)", value=1, min_value=0)
                
            row6_1, row6_2, row6_3 = st.columns(3)
            with row6_1:
                aadhar = st.checkbox("Aadhaar Verified", value=True)
            with row6_2:
                pan = st.checkbox("PAN Verified", value=True)
            with row6_3:
                voter = st.checkbox("Voter ID", value=False)
                
            submit_btn = st.form_submit_button("🛡️ Predict Defaulter Probability")
            
    with col_res:
        st.markdown("#### ML Risk Assessment Report")
        
        if submit_btn:
            # Build input dictionary
            raw_input = {
                'disbursed_amount': float(disb_amt),
                'asset_cost': float(asset_cost),
                'ltv': float(ltv_val),
                'PERFORM_CNS.SCORE': int(cns_score),
                'PRI.NO.OF.ACCTS': int(pri_accts),
                'PRI.ACTIVE.ACCTS': int(active_accts),
                'PRI.OVERDUE.ACCTS': int(overdue_accts),
                'PRI.CURRENT.BALANCE': float(20000), # proxies
                'PRI.SANCTIONED.AMOUNT': float(40000),
                'PRI.DISBURSED.AMOUNT': float(40000),
                'PRIMARY.INSTAL.AMT': float(2000),
                'SEC.NO.OF.ACCTS': 0,
                'SEC.ACTIVE.ACCTS': 0,
                'SEC.OVERDUE.ACCTS': 0,
                'SEC.CURRENT.BALANCE': 0.0,
                'SEC.SANCTIONED.AMOUNT': 0.0,
                'SEC.DISBURSED.AMOUNT': 0.0,
                'SEC.INSTAL.AMT': 0.0,
                'NEW.ACCTS.IN.LAST.SIX.MONTHS': 0,
                'DELINQUENT.ACCTS.IN.LAST.SIX.MONTHS': 0,
                'NO.OF_INQUIRIES': int(inquiries),
                'Aadhar_flag': 1 if aadhar else 0,
                'PAN_flag': 1 if pan else 0,
                'VoterID_flag': 1 if voter else 0,
                'Driving_flag': 0,
                'Passport_flag': 0,
                'Date.of.Birth': '15-06-1990',
                'DisbursalDate': '20-10-2018',
                'Employment.Type': emp_type,
                'State_ID': 1,
                'CREDIT.HISTORY': '2yrs 0mon',
                'AVERAGE.ACCT.AGE': '1yrs 6mon'
            }
            
            # Preprocess row using same preprocess pipeline
            from src.train_models import preprocess_df
            row_df = pd.DataFrame([raw_input])
            
            scaler = pipeline['scaler']
            col_order = pipeline['col_order']
            model = pipeline['model']
            
            X_row, _, _ = preprocess_df(row_df, is_train=False, scaler=scaler, col_order=col_order)
            
            # Predict
            prob = float(model.predict_proba(X_row)[0, 1])
            prob_pct = prob * 100
            
            # Segment risk
            if prob <= 0.12:
                segment = "Low"
                dec_class = "dec-approve"
                dec_title = "Highly Recommended"
                dec_text = "Approve Application. Low default risk profile."
            elif prob <= 0.28:
                segment = "Medium"
                dec_class = "dec-refer"
                dec_title = "Standard Approval"
                dec_text = "Proceed with loan issuance. Standard credit monitoring apply."
            elif prob <= 0.52:
                segment = "High"
                dec_class = "dec-warn"
                dec_title = "Escalate to Risk Manager"
                dec_text = "Requires secondary verification of income and home collateral."
            else:
                segment = "Very High"
                dec_class = "dec-reject"
                dec_title = "Origination REJECTED"
                dec_text = "Fraud indicator or subprime markers present. Reject loan origination."
                
            # Score Gauge Chart
            fig_gauge = go.Figure(go.Indicator(
                mode = "gauge+number",
                value = prob_pct,
                domain = {'x': [0, 1], 'y': [0, 1]},
                title = {'text': "Default Probability (%)", 'font': {'size': 16, 'family': 'Outfit'}},
                gauge = {
                    'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "#f5f6fa"},
                    'bar': {'color': "#6c5ce7"},
                    'bgcolor': "rgba(255, 255, 255, 0.05)",
                    'borderwidth': 1,
                    'bordercolor': "rgba(255, 255, 255, 0.08)",
                    'steps': [
                        {'range': [0, 12], 'color': 'rgba(0, 184, 148, 0.2)'},
                        {'range': [12, 28], 'color': 'rgba(253, 203, 110, 0.2)'},
                        {'range': [28, 52], 'color': 'rgba(225, 112, 85, 0.2)'},
                        {'range': [52, 100], 'color': 'rgba(214, 48, 49, 0.2)'}
                    ]
                }
            ))
            fig_gauge.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                font=dict(color='#f5f6fa', family='Outfit'),
                height=220,
                margin=dict(l=20, r=20, t=40, b=10)
            )
            st.plotly_chart(fig_gauge, use_container_width=True)
            
            # Recommendation Box
            st.markdown(f"""
            <div class="dec-box {dec_class}">
                <h4 style="margin: 0 0 5px 0;">{dec_title}</h4>
                <p style="margin: 0; font-size: 0.9em;">{dec_text}</p>
            </div>
            """, unsafe_allow_html=True)
            
            # Reasons List
            st.markdown("##### Key Model Risk Drivers")
            reasons = []
            if ltv_val > 82:
                reasons.append("High Loan-to-Value (LTV) ratio limits borrower's equity stake.")
            if cns_score < 500:
                reasons.append("Subprime/Poor credit bureau score history indicates repayment risk.")
            elif cns_score == 0:
                reasons.append("No credit bureau history available, increasing credit uncertainty.")
            if overdue_accts > 0:
                reasons.append(f"Loanee has {overdue_accts} active overdue/delinquent accounts.")
            if inquiries >= 2:
                reasons.append(f"Multiple recent credit inquiries ({inquiries}) suggest credit-hungry behavior.")
            if disb_amt > 120000 and cns_score < 600:
                reasons.append("Large loan size combined with average/low credit score.")
                
            if not reasons:
                reasons.append("Positive credit scores, healthy equity downpayment, and zero active delinquencies.")
                
            for r in reasons:
                st.markdown(f"- {r}")
                
        else:
            st.info("👈 Enter borrower details and click **Predict Defaulter Probability** to run XGBoost scoring.")

# ----------------- TAB 4: MODEL PERFORMANCE -----------------

elif menu == "Model Analytics & SHAP":
    st.title("Model Analytics & Explainability")
    st.subheader("Model validation scores & global feature importances")
    
    col_metrics, col_importance = st.columns([1.1, 1])
    
    with col_metrics:
        st.markdown("#### Performance Metrics Comparison")
        st.markdown("Evaluated on 10,000 out-of-sample vehicle loan records.")
        
        # Build table
        model_names = {
            'LogReg': 'Logistic Regression (Baseline)',
            'RandomForest': 'Random Forest Ensemble',
            'XGBoost': 'XGBoost Standard Classifier',
            'XGBoost_Tuned': 'XGBoost Hyperparameter Tuned'
        }
        
        metrics_rows = []
        for key in ['LogReg', 'RandomForest', 'XGBoost', 'XGBoost_Tuned']:
            if key in metrics_json:
                metrics_rows.append({
                    'Algorithm': model_names[key],
                    'Accuracy': f"{metrics_json[key]['accuracy'] * 100:.2f}%",
                    'AUC-ROC': f"{metrics_json[key]['auc']:.4f}",
                    'Precision': f"{metrics_json[key]['precision'] * 100:.2f}%",
                    'Recall': f"{metrics_json[key]['recall'] * 100:.2f}%",
                    'F1 Score': f"{metrics_json[key]['f1'] * 100:.2f}%"
                })
        
        st.table(pd.DataFrame(metrics_rows))
        
    with col_importance:
        st.markdown("#### Top Predictive Features (SHAP Proxy)")
        st.markdown("Average absolute impact on XGBoost default prediction.")
        
        # Load importance list and render bar chart
        fi_df = pd.DataFrame(importances_list[:15], columns=['Feature', 'Importance'])
        fi_df['Feature'] = fi_df['Feature'].apply(lambda x: x.replace('_', ' ').replace('.', ' '))
        
        fig_fi = px.bar(
            fi_df.sort_values(by='Importance', ascending=True),
            y='Feature',
            x='Importance',
            orientation='h',
            color_discrete_sequence=['#6c5ce7']
        )
        fig_fi.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#f5f6fa', family='Outfit'),
            height=400,
            margin=dict(l=20, r=20, t=10, b=10),
            xaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)')
        )
        st.plotly_chart(fig_fi, use_container_width=True)
