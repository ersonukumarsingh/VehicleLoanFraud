// RiskGuard Application Controller
document.addEventListener("DOMContentLoaded", () => {
    // Tab switching elements
    const navItems = document.querySelectorAll(".nav-item");
    const tabContents = document.querySelectorAll(".tab-content");
    const viewTitle = document.getElementById("view-title");

    // Charts references
    let trendChart = null;
    let segmentChart = null;
    let empChart = null;
    let stateChart = null;
    let importanceChart = null;

    // 1. Navigation Controller
    navItems.forEach(item => {
        item.addEventListener("click", (e) => {
            e.preventDefault();
            const tabId = item.getAttribute("data-tab");
            
            // Toggle active sidebar tab
            navItems.forEach(nav => nav.classList.remove("active"));
            item.classList.add("active");
            
            // Toggle active tab content pane
            tabContents.forEach(content => content.classList.remove("active"));
            const targetContent = document.getElementById(`tab-${tabId}`);
            if (targetContent) {
                targetContent.classList.add("active");
            }
            
            // Update Title
            const titleMap = {
                'overview': 'Executive Risk Overview',
                'fraud': 'Fraud & Risk Explorer',
                'simulator': 'What-If Loan Risk Simulator',
                'models': 'Model Explainability & SHAP Analytics'
            };
            viewTitle.textContent = titleMap[tabId] || 'Risk Control Tower';
            
            // Render specific components if needed when tab shifts
            if (tabId === 'models') {
                loadModelPerformance();
            }
        });
    });

    // Color constants matching theme
    const colors = {
        primary: '#6c5ce7',
        primaryGlow: 'rgba(108, 92, 231, 0.2)',
        secondary: '#00cec9',
        low: '#00b894',
        medium: '#fdcb6e',
        high: '#e17055',
        veryHigh: '#d63031',
        textSec: '#8b92ad',
        gridBorder: 'rgba(255, 255, 255, 0.05)'
    };

    // Helper to format currency
    function formatCurrency(val) {
        return new Intl.NumberFormat('en-US', {
            style: 'currency',
            currency: 'USD',
            maximumFractionDigits: 0
        }).format(val);
    }

    // 2. Fetch and Load Dashboard Stats
    async function loadDashboardStats() {
        try {
            const res = await fetch("/api/stats");
            const data = await res.json();
            
            if (data.error) {
                console.error("API error:", data.error);
                return;
            }

            // Update KPI cards
            document.getElementById("kpi-loans").textContent = data.total_loans.toLocaleString();
            document.getElementById("kpi-disbursed").textContent = formatCurrency(data.total_disbursed);
            document.getElementById("kpi-default-rate").textContent = `${(data.overall_default_rate * 100).toFixed(2)}%`;
            document.getElementById("kpi-savings").textContent = formatCurrency(data.predicted_savings);
            
            // Render Time Series Disbursals vs Defaults
            renderTrendChart(data.time_data);
            
            // Render Risk Segment chart
            renderSegmentChart(data.risk_breakdown);
            
            // Render Employment Type chart
            renderEmploymentChart(data.emp_data);
            
            // Render State Exposure chart
            renderStateChart(data.state_data);

            // Populate high risk tables
            populateHighRiskQueue(data.high_risk_list);

            // Populate branch risks
            populateBranchRisks(data.top_risk_branches);

        } catch (err) {
            console.error("Failed to load dashboard statistics:", err);
        }
    }

    // Chart.js helper for chart settings
    const baseChartOptions = {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
            legend: {
                labels: {
                    color: '#f5f6fa',
                    font: { family: 'Outfit', size: 12 }
                }
            }
        },
        scales: {
            x: {
                grid: { color: colors.gridBorder },
                ticks: { color: colors.textSec, font: { family: 'Outfit' } }
            },
            y: {
                grid: { color: colors.gridBorder },
                ticks: { color: colors.textSec, font: { family: 'Outfit' } }
            }
        }
    };

    function renderTrendChart(timeData) {
        // Sort timeData by key 'disbursal_dt'
        timeData.sort((a, b) => a.disbursal_dt.localeCompare(b.disbursal_dt));
        
        const labels = timeData.map(d => d.disbursal_dt);
        const loansCount = timeData.map(d => d.total_loans);
        const defaultsCount = timeData.map(d => d.defaults);
        
        const ctx = document.getElementById("trendChart").getContext("2d");
        if (trendChart) trendChart.destroy();
        
        trendChart = new Chart(ctx, {
            type: 'bar',
            data: {
                labels: labels,
                datasets: [
                    {
                        label: 'Total Disbursed Loans',
                        data: loansCount,
                        backgroundColor: 'rgba(108, 92, 231, 0.55)',
                        borderColor: colors.primary,
                        borderWidth: 1.5,
                        yAxisID: 'y'
                    },
                    {
                        label: 'Defaulted Records',
                        data: defaultsCount,
                        type: 'line',
                        borderColor: colors.veryHigh,
                        backgroundColor: 'rgba(214, 48, 49, 0.1)',
                        pointBackgroundColor: colors.veryHigh,
                        borderWidth: 3.5,
                        tension: 0.35,
                        yAxisID: 'y1'
                    }
                ]
            },
            options: {
                ...baseChartOptions,
                scales: {
                    x: {
                        grid: { color: colors.gridBorder },
                        ticks: { color: colors.textSec }
                    },
                    y: {
                        position: 'left',
                        grid: { color: colors.gridBorder },
                        ticks: { color: colors.textSec }
                    },
                    y1: {
                        position: 'right',
                        grid: { drawOnChartArea: false },
                        ticks: { color: colors.textSec }
                    }
                }
            }
        });
    }

    function renderSegmentChart(breakdown) {
        const labels = ['Low', 'Medium', 'High', 'Very High'];
        const values = labels.map(lbl => (breakdown[lbl]?.default_rate * 100) || 0);
        
        const ctx = document.getElementById("segmentChart").getContext("2d");
        if (segmentChart) segmentChart.destroy();
        
        segmentChart = new Chart(ctx, {
            type: 'bar',
            data: {
                labels: labels,
                datasets: [{
                    label: 'Default Rate (%)',
                    data: values,
                    backgroundColor: [colors.low, colors.medium, colors.high, colors.veryHigh],
                    borderRadius: 8
                }]
            },
            options: {
                ...baseChartOptions,
                plugins: {
                    legend: { display: false }
                }
            }
        });
    }

    function renderEmploymentChart(empData) {
        const labels = empData.map(d => d['Employment.Type']);
        const values = empData.map(d => d.default_rate * 100);
        
        const ctx = document.getElementById("empChart").getContext("2d");
        if (empChart) empChart.destroy();
        
        empChart = new Chart(ctx, {
            type: 'doughnut',
            data: {
                labels: labels,
                datasets: [{
                    data: values,
                    backgroundColor: ['rgba(0, 206, 201, 0.75)', 'rgba(108, 92, 231, 0.75)', 'rgba(255, 255, 255, 0.1)'],
                    borderColor: ['#00cec9', colors.primary, 'rgba(255,255,255,0.08)'],
                    borderWidth: 1
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: {
                        position: 'bottom',
                        labels: { color: '#f5f6fa', font: { family: 'Outfit' } }
                    }
                }
            }
        });
    }

    function renderStateChart(stateData) {
        // Select top 8 states by disbursed exposure
        stateData.sort((a, b) => b.disbursed - a.disbursed);
        const topStates = stateData.slice(0, 8);
        
        const labels = topStates.map(d => `State ${d.State_ID}`);
        const exposure = topStates.map(d => d.disbursed / 1000); // in thousands
        
        const ctx = document.getElementById("stateChart").getContext("2d");
        if (stateChart) stateChart.destroy();
        
        stateChart = new Chart(ctx, {
            type: 'bar',
            data: {
                labels: labels,
                datasets: [{
                    label: 'Exposure ($K)',
                    data: exposure,
                    backgroundColor: 'rgba(0, 206, 201, 0.6)',
                    borderColor: colors.secondary,
                    borderWidth: 1.5,
                    borderRadius: 6
                }]
            },
            options: {
                ...baseChartOptions,
                indexAxis: 'y'
            }
        });
    }

    function populateHighRiskQueue(queue) {
        const tbody = document.getElementById("high-risk-tbody");
        tbody.innerHTML = "";
        
        queue.forEach(item => {
            const tr = document.createElement("tr");
            tr.innerHTML = `
                <td>#${item.UniqueID}</td>
                <td>$${item.disbursed_amount.toLocaleString(undefined, {maximumFractionDigits: 0})}</td>
                <td>$${item.asset_cost.toLocaleString(undefined, {maximumFractionDigits: 0})}</td>
                <td>${item.ltv.toFixed(1)}%</td>
                <td>${item['PERFORM_CNS.SCORE'] > 0 ? item['PERFORM_CNS.SCORE'] : '<span class="text-glow-orange">No History</span>'}</td>
                <td>${item['Employment.Type']}</td>
                <td><strong>${(item.risk_score * 100).toFixed(1)}%</strong></td>
                <td><span class="badge badge-very-high">Warning</span></td>
            `;
            tbody.appendChild(tr);
        });
    }

    function populateBranchRisks(branches) {
        const list = document.getElementById("branch-risk-list");
        list.innerHTML = "";
        
        branches.forEach(b => {
            const div = document.createElement("div");
            div.className = "branch-risk-item animate-fade-in";
            
            const riskColor = b.default_rate > 0.35 ? colors.veryHigh : (b.default_rate > 0.22 ? colors.high : colors.medium);
            
            div.innerHTML = `
                <div class="branch-info">
                    <span class="branch-name">Branch #${b.branch_id}</span>
                    <span class="branch-loans">${b.count} applications processed</span>
                </div>
                <span class="branch-rate" style="color: ${riskColor}">${(b.default_rate * 100).toFixed(1)}%</span>
            `;
            list.appendChild(div);
        });
    }

    // 3. Load Model Comparison & Feature Importances
    async function loadModelPerformance() {
        try {
            // Load metrics json
            const metricsRes = await fetch("/api/metrics");
            const metricsData = await metricsRes.json();
            
            const tbody = document.getElementById("model-metrics-tbody");
            tbody.innerHTML = "";
            
            const modelNames = {
                'LogReg': 'Logistic Regression (Baseline)',
                'RandomForest': 'Random Forest Ensemble',
                'XGBoost': 'XGBoost Standard Classifier',
                'XGBoost_Tuned': 'XGBoost Hyperparameter Tuned'
            };
            
            // Order to display
            const order = ['LogReg', 'RandomForest', 'XGBoost', 'XGBoost_Tuned'];
            
            order.forEach(key => {
                if (metricsData[key]) {
                    const row = metricsData[key];
                    const tr = document.createElement("tr");
                    
                    const isBest = key === 'XGBoost_Tuned';
                    tr.style.fontWeight = isBest ? '700' : 'normal';
                    if (isBest) tr.classList.add("bg-purple-light");
                    
                    tr.innerHTML = `
                        <td>${modelNames[key]} ${isBest ? '<i class="fa-solid fa-star text-glow-purple"></i>' : ''}</td>
                        <td>${(row.accuracy * 100).toFixed(2)}%</td>
                        <td>${row.auc.toFixed(4)}</td>
                        <td>${(row.precision * 100).toFixed(2)}%</td>
                        <td>${(row.recall * 100).toFixed(2)}%</td>
                        <td>${(row.f1 * 100).toFixed(2)}%</td>
                    `;
                    tbody.appendChild(tr);
                }
            });
            
            // Load Feature Importances
            const fiRes = await fetch("/api/feature_importance");
            const fiData = await fiRes.json();
            renderImportanceChart(fiData);
            
        } catch (err) {
            console.error("Failed to load model performance analysis:", err);
        }
    }

    function renderImportanceChart(fiData) {
        const labels = fiData.map(d => d[0].replace('_', ' ').replace('.', ' '));
        const values = fiData.map(d => d[1]);
        
        const ctx = document.getElementById("importanceChart").getContext("2d");
        if (importanceChart) importanceChart.destroy();
        
        importanceChart = new Chart(ctx, {
            type: 'bar',
            data: {
                labels: labels,
                datasets: [{
                    label: 'Feature Weight / Gain Ratio',
                    data: values,
                    backgroundColor: 'rgba(108, 92, 231, 0.7)',
                    borderColor: colors.primary,
                    borderWidth: 1.5,
                    borderRadius: 5
                }]
            },
            options: {
                ...baseChartOptions,
                indexAxis: 'y',
                plugins: {
                    legend: { display: false }
                }
            }
        });
    }

    // 4. Run Risk Simulator
    const simForm = document.getElementById("sim-form");
    const resultPlaceholder = document.getElementById("result-placeholder");
    const resultContent = document.getElementById("result-content");
    
    simForm.addEventListener("submit", async (e) => {
        e.preventDefault();
        
        // Disable predict button loading animation
        const btn = document.getElementById("btn-run-sim");
        const originalText = btn.innerHTML;
        btn.innerHTML = '<i class="fa-solid fa-circle-notch fa-spin"></i> Processing XGBoost Score...';
        btn.disabled = true;
        
        // Collect form fields
        const formData = {
            disbursed_amount: parseFloat(document.getElementById("disbursed_amount").value),
            asset_cost: parseFloat(document.getElementById("asset_cost").value),
            ltv: parseFloat(document.getElementById("ltv").value),
            cns_score: parseInt(document.getElementById("cns_score").value),
            employment_type: document.getElementById("employment_type").value,
            age_at_disbursal: parseInt(document.getElementById("age_at_disbursal").value),
            pri_no_of_accts: parseInt(document.getElementById("pri_no_of_accts").value),
            pri_active_accts: parseInt(document.getElementById("pri_active_accts").value),
            pri_overdue_accts: parseInt(document.getElementById("pri_overdue_accts").value),
            no_of_inquiries: parseInt(document.getElementById("no_of_inquiries").value),
            aadhar_flag: document.getElementById("aadhar_flag").checked ? 1 : 0,
            pan_flag: document.getElementById("pan_flag").checked ? 1 : 0,
            voterid_flag: document.getElementById("voterid_flag").checked ? 1 : 0
        };

        try {
            const res = await fetch("/api/predict", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(formData)
            });
            const data = await res.json();
            
            btn.innerHTML = originalText;
            btn.disabled = false;

            if (data.error) {
                alert("Prediction Error: " + data.error);
                return;
            }

            // Display Results
            resultPlaceholder.classList.add("hidden");
            resultContent.classList.remove("hidden");

            // Probability score
            const probPct = data.risk_score * 100;
            document.getElementById("result-prob").textContent = `${probPct.toFixed(1)}%`;
            
            // Risk Segment badge styling
            const badge = document.getElementById("result-segment");
            badge.textContent = `${data.risk_segment} RISK`;
            badge.className = "risk-badge"; // reset classes
            
            let strokeColor = colors.low;
            let decisionTitle = "Approved Application";
            let decisionText = "Excellent credit and asset values. Process loan disbursal.";
            let decisionClass = "bg-green-light";

            if (data.risk_segment === "Low") {
                badge.classList.add("badge-low");
                strokeColor = colors.low;
                decisionTitle = "Highly Recommended";
                decisionText = "Low default threat. Meets premium scoring profiles.";
                decisionClass = "decision-approve";
            } else if (data.risk_segment === "Medium") {
                badge.classList.add("badge-medium");
                strokeColor = colors.medium;
                decisionTitle = "Standard Approval";
                decisionText = "Standard risk profile. Proceed with secondary collateral checks.";
                decisionClass = "decision-refer";
            } else if (data.risk_segment === "High") {
                badge.classList.add("badge-high");
                strokeColor = colors.high;
                decisionTitle = "Escalate to Risk Manager";
                decisionText = "Elevated risk parameters detected. Requires manual review of income certificates.";
                decisionClass = "decision-warn";
            } else {
                badge.classList.add("badge-very-high");
                strokeColor = colors.veryHigh;
                decisionTitle = "Application REJECTED";
                decisionText = "High default and potential fraud pattern threat. Deny origination.";
                decisionClass = "decision-reject";
            }

            // Update decision box styling
            const decBox = document.getElementById("decision-box");
            decBox.className = `decision-box ${decisionClass}`;
            document.getElementById("decision-title").textContent = decisionTitle;
            document.getElementById("decision-text").textContent = decisionText;

            // Render score ring conic gradient progress
            const ring = document.getElementById("score-ring");
            ring.style.background = `conic-gradient(${strokeColor} 0% ${probPct}%, rgba(255,255,255,0.05) ${probPct}% 100%)`;

            // Clear and append key drivers
            const list = document.getElementById("reasons-list");
            list.innerHTML = "";
            data.reasons.forEach(r => {
                const li = document.createElement("li");
                li.textContent = r;
                list.appendChild(li);
            });

        } catch (err) {
            btn.innerHTML = originalText;
            btn.disabled = false;
            console.error("Simulation failure:", err);
            alert("Failed to reach scoring engine API.");
        }
    });

    // Auto-calculate LTV dynamically on input changes
    const disbAmtInput = document.getElementById("disbursed_amount");
    const assetCostInput = document.getElementById("asset_cost");
    const ltvInput = document.getElementById("ltv");

    function calculateLTV() {
        const cost = parseFloat(assetCostInput.value) || 0;
        const disb = parseFloat(disbAmtInput.value) || 0;
        if (cost > 0) {
            ltvInput.value = ((disb / cost) * 100).toFixed(1);
        }
    }
    
    disbAmtInput.addEventListener("input", calculateLTV);
    assetCostInput.addEventListener("input", calculateLTV);

    // Initial Load
    loadDashboardStats();
});
