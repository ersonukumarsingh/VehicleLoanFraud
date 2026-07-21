import os
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

def generate_loan_dataset(num_rows=50000, random_seed=42):
    np.random.seed(random_seed)
    
    # 1. Unique ID
    unique_ids = np.arange(100000, 100000 + num_rows)
    
    # 2. Financials
    # Asset cost: 50,000 to 200,000 (representing vehicles/tractors/two-wheelers)
    asset_cost = np.random.normal(90000, 25000, num_rows).clip(40000, 300000)
    
    # LTV (Loan-to-Value) percentage: typically 50% to 95%
    ltv = np.random.normal(78, 10, num_rows).clip(50, 95)
    
    # Disbursed amount based on asset cost and LTV
    disbursed_amount = (asset_cost * (ltv / 100.0)).clip(20000, 250000)
    # Recalculate true LTV slightly due to clipping
    ltv = (disbursed_amount / asset_cost) * 100.0
    
    # 3. Demographics & Identifiers
    # States, branches, suppliers
    state_ids = np.random.choice([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15], num_rows)
    branch_ids = np.random.randint(1, 100, num_rows)
    supplier_ids = np.random.randint(1000, 5000, num_rows)
    manufacturer_ids = np.random.choice([45, 48, 51, 86, 120, 145], num_rows)
    employee_code_ids = np.random.randint(100, 10000, num_rows)
    
    # Dates of Birth & Disbursal
    # DisbursalDate in 2018 (matching the original L&T FinHack dates)
    disbursal_start_date = datetime(2018, 1, 1)
    disbursal_dates = [disbursal_start_date + timedelta(days=int(np.random.randint(0, 300))) for _ in range(num_rows)]
    disbursal_dates_str = [d.strftime("%d-%m-%y") for d in disbursal_dates]
    
    # Date of Birth: borrower age between 18 and 65
    birth_dates_str = []
    for d_date in disbursal_dates:
        age_days = int(np.random.randint(18*365, 65*365))
        b_date = d_date - timedelta(days=age_days)
        birth_dates_str.append(b_date.strftime("%d-%m-%y"))
        
    # Employment Type (Salaried, Self employed, or missing)
    emp_choices = ['Salaried', 'Self employed', np.nan]
    employment_type = np.random.choice(emp_choices, num_rows, p=[0.43, 0.54, 0.03])
    
    # KYC flags
    aadhar_flag = np.random.choice([0, 1], num_rows, p=[0.16, 0.84])
    pan_flag = np.random.choice([0, 1], num_rows, p=[0.92, 0.08])
    voterid_flag = np.random.choice([0, 1], num_rows, p=[0.85, 0.15])
    driving_flag = np.random.choice([0, 1], num_rows, p=[0.98, 0.02])
    passport_flag = np.random.choice([0, 1], num_rows, p=[0.998, 0.002])
    mobile_no_avl_flag = np.ones(num_rows, dtype=int)
    
    # 4. Credit Bureau Info
    # Check if loanee has bureau history
    has_bureau = np.random.choice([0, 1], num_rows, p=[0.50, 0.50])
    
    cns_scores = np.zeros(num_rows, dtype=int)
    cns_descriptions = []
    
    # Primary accounts details
    pri_no_of_accts = np.zeros(num_rows, dtype=int)
    pri_active_accts = np.zeros(num_rows, dtype=int)
    pri_overdue_accts = np.zeros(num_rows, dtype=int)
    pri_current_balance = np.zeros(num_rows)
    pri_sanctioned_amount = np.zeros(num_rows)
    pri_disbursed_amount = np.zeros(num_rows)
    pri_instal_amt = np.zeros(num_rows)
    
    # Secondary accounts (typically rare, e.g. 2% of population)
    sec_no_of_accts = np.zeros(num_rows, dtype=int)
    sec_active_accts = np.zeros(num_rows, dtype=int)
    sec_overdue_accts = np.zeros(num_rows, dtype=int)
    sec_current_balance = np.zeros(num_rows)
    sec_sanctioned_amount = np.zeros(num_rows)
    sec_disbursed_amount = np.zeros(num_rows)
    sec_instal_amt = np.zeros(num_rows)
    
    # Activity and Inquiries
    new_accts_6m = np.zeros(num_rows, dtype=int)
    delinquent_accts_6m = np.zeros(num_rows, dtype=int)
    average_acct_age = []
    credit_history_len = []
    no_of_inquiries = np.zeros(num_rows, dtype=int)
    
    cns_desc_mapping = {
        'No_History': 'No Bureau History Available',
        'Very_Low': ['A-Very Low Risk', 'B-Very Low Risk', 'C-Very Low Risk', 'D-Very Low Risk'],
        'Low': ['E-Low Risk', 'F-Low Risk', 'G-Low Risk'],
        'Medium': ['H-Medium Risk', 'I-Medium Risk'],
        'High': ['J-High Risk', 'K-High Risk'],
        'Very_High': ['L-Very High Risk', 'M-Very High Risk']
    }
    
    for i in range(num_rows):
        if has_bureau[i] == 0:
            cns_scores[i] = 0
            cns_descriptions.append(cns_desc_mapping['No_History'])
            average_acct_age.append("0yrs 0mon")
            credit_history_len.append("0yrs 0mon")
            no_of_inquiries[i] = np.random.choice([0, 1, 2], p=[0.8, 0.15, 0.05])
        else:
            # Score distribution (300-850)
            score = int(np.random.normal(620, 120))
            score = max(300, min(890, score))
            cns_scores[i] = score
            
            # Match score with description
            if score >= 750:
                desc = np.random.choice(cns_desc_mapping['Very_Low'])
            elif score >= 700:
                desc = np.random.choice(cns_desc_mapping['Low'])
            elif score >= 600:
                desc = np.random.choice(cns_desc_mapping['Medium'])
            elif score >= 500:
                desc = np.random.choice(cns_desc_mapping['High'])
            else:
                desc = np.random.choice(cns_desc_mapping['Very_High'])
            cns_descriptions.append(desc)
            
            # Accounts
            accts = int(np.random.geometric(0.3)) # average 3 accounts
            pri_no_of_accts[i] = accts
            active = np.random.randint(0, accts + 1)
            pri_active_accts[i] = active
            
            # If they have active accounts, they might have overdue ones
            if active > 0:
                overdue = np.random.choice([0, 1, 2], p=[0.85, 0.12, 0.03])
                pri_overdue_accts[i] = min(overdue, active)
                
                # Balances
                pri_current_balance[i] = np.clip(np.random.normal(50000 * active, 40000), 0, 500000)
                pri_sanctioned_amount[i] = np.clip(np.random.normal(80000 * active, 50000), 10000, 1000000)
                pri_disbursed_amount[i] = pri_sanctioned_amount[i] * np.random.uniform(0.8, 1.0)
                pri_instal_amt[i] = np.clip(np.random.normal(3000 * active, 1500), 0, 50000)
            
            # Secondary account (rare)
            if np.random.rand() < 0.02:
                sec_no_of_accts[i] = 1
                sec_active_accts[i] = np.random.choice([0, 1])
                if sec_active_accts[i] > 0:
                    sec_current_balance[i] = np.random.uniform(10000, 100000)
                    sec_sanctioned_amount[i] = np.random.uniform(20000, 150000)
                    sec_disbursed_amount[i] = sec_sanctioned_amount[i]
                    sec_instal_amt[i] = np.random.uniform(1000, 8000)
            
            # History details
            new_accts_6m[i] = np.random.choice([0, 1, 2], p=[0.75, 0.20, 0.05])
            delinquent_accts_6m[i] = np.random.choice([0, 1], p=[0.93, 0.07])
            if pri_overdue_accts[i] > 0:
                delinquent_accts_6m[i] = np.random.choice([0, 1], p=[0.4, 0.6])
                
            inq = np.random.choice([0, 1, 2, 3, 4], p=[0.6, 0.2, 0.1, 0.07, 0.03])
            no_of_inquiries[i] = inq
            
            # Age strings
            age_years = np.random.randint(0, 8)
            age_months = np.random.randint(0, 12)
            average_acct_age.append(f"{age_years}yrs {age_months}mon")
            
            hist_years = max(age_years, np.random.randint(0, 12))
            hist_months = np.random.randint(0, 12)
            credit_history_len.append(f"{hist_years}yrs {hist_months}mon")
            
    # 5. Target Variable Generation (loan_default)
    # Define a logit relationship to make the learning possible and realistic
    logit = -1.8  # baseline log-odds (default rate around 20%)
    
    # Impact of LTV (High LTV = higher risk)
    logit += 0.05 * (ltv - 77)
    
    # Impact of Credit Score (Low credit score / No score = higher risk)
    # If no history, penalize slightly. If score exists, score acts linearly
    score_effect = np.zeros(num_rows)
    for i in range(num_rows):
        if cns_scores[i] == 0:
            score_effect[i] = 0.2  # moderate penalty for no history
        else:
            score_effect[i] = -0.004 * (cns_scores[i] - 620)
    logit += score_effect
    
    # Impact of employment type (Self employed is slightly riskier)
    se_flag = (employment_type == 'Self employed').astype(int)
    logit += 0.25 * se_flag
    
    # Impact of prior overdue accounts (highly predictive)
    logit += 0.6 * pri_overdue_accts
    
    # Impact of inquiries (more inquiries = credit hungry = higher risk)
    logit += 0.25 * no_of_inquiries
    
    # Impact of missing KYC (using VoterID instead of Aadhar or PAN can represent higher risk)
    no_primary_kyc = ((aadhar_flag == 0) & (pan_flag == 0)).astype(int)
    logit += 0.4 * no_primary_kyc
    
    # Compute probability
    prob = 1.0 / (1.0 + np.exp(-logit))
    
    # Sample defaults
    loan_default = np.random.binomial(1, prob)
    
    # Assemble into DataFrame
    df = pd.DataFrame({
        'UniqueID': unique_ids,
        'disbursed_amount': disbursed_amount,
        'asset_cost': asset_cost,
        'ltv': ltv,
        'branch_id': branch_ids,
        'supplier_id': supplier_ids,
        'manufacturer_id': manufacturer_ids,
        'Current_pincode_ID': np.random.randint(1000, 9999, num_rows),
        'Date.of.Birth': birth_dates_str,
        'Employment.Type': employment_type,
        'DisbursalDate': disbursal_dates_str,
        'State_ID': state_ids,
        'Employee_code_ID': employee_code_ids,
        'MobileNo_Avl_Flag': mobile_no_avl_flag,
        'Aadhar_flag': aadhar_flag,
        'PAN_flag': pan_flag,
        'VoterID_flag': voterid_flag,
        'Driving_flag': driving_flag,
        'Passport_flag': passport_flag,
        'PERFORM_CNS.SCORE': cns_scores,
        'PERFORM_CNS.SCORE.DESCRIPTION': cns_descriptions,
        'PRI.NO.OF.ACCTS': pri_no_of_accts,
        'PRI.ACTIVE.ACCTS': pri_active_accts,
        'PRI.OVERDUE.ACCTS': pri_overdue_accts,
        'PRI.CURRENT.BALANCE': pri_current_balance,
        'PRI.SANCTIONED.AMOUNT': pri_sanctioned_amount,
        'PRI.DISBURSED.AMOUNT': pri_disbursed_amount,
        'SEC.NO.OF.ACCTS': sec_no_of_accts,
        'SEC.ACTIVE.ACCTS': sec_active_accts,
        'SEC.OVERDUE.ACCTS': sec_overdue_accts,
        'SEC.CURRENT.BALANCE': sec_current_balance,
        'SEC.SANCTIONED.AMOUNT': sec_sanctioned_amount,
        'SEC.DISBURSED.AMOUNT': sec_disbursed_amount,
        'PRIMARY.INSTAL.AMT': pri_instal_amt,
        'SEC.INSTAL.AMT': sec_instal_amt,
        'NEW.ACCTS.IN.LAST.SIX.MONTHS': new_accts_6m,
        'DELINQUENT.ACCTS.IN.LAST.SIX.MONTHS': delinquent_accts_6m,
        'AVERAGE.ACCT.AGE': average_acct_age,
        'CREDIT.HISTORY': credit_history_len,
        'NO.OF_INQUIRIES': no_of_inquiries,
        'loan_default': loan_default
    })
    
    return df

if __name__ == "__main__":
    print("Generating synthetic loan default dataset...")
    df = generate_loan_dataset(num_rows=50000)
    
    # Split into train and test
    os.makedirs("data", exist_ok=True)
    
    train_size = int(len(df) * 0.8)
    train_df = df.iloc[:train_size]
    test_df = df.iloc[train_size:]
    
    train_df.to_csv("data/train.csv", index=False)
    test_df.to_csv("data/test.csv", index=False)
    
    print(f"Data generation complete. Total rows: {len(df)}")
    print(f"Saved: data/train.csv ({len(train_df)} rows) and data/test.csv ({len(test_df)} rows)")
    print(f"Baseline default rate: {df['loan_default'].mean() * 100:.2f}%")
