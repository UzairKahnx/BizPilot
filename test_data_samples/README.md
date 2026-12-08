# BizPilot Test Data Samples

Agent performance checking scenarios. Each subfolder contains the input files
accepted by the BizPilot Streamlit app:

| File | Required? |
|---|---|
| sales.csv | Yes |
| inventory.csv | Yes |
| expenses.csv | Recommended (optional) |
| reviews.csv | Optional |
| competitors.csv | Optional |
| profile.csv | Yes (business profile form) |

Scenarios:
1. scenario_1_healthy_business - baseline, all green
2. scenario_2_stockout_risk - Linen Shirt ~3 days of cover
3. scenario_3_negative_margin - Rain Jacket loses money per unit
4. scenario_4_cash_shortfall - cash below upcoming bills
5. scenario_5_delivery_complaints - 60% delivery complaints
6. scenario_6_competitor_price_drop - Denim Jeans 15% cheaper
7. scenario_7_edge_cases_bad_input - malformed columns / empty files
8. scenario_8_scale_50k_rows - 50k sales rows for scale test

How to use:
- Open http://localhost:8501 (BizPilot app)
- Upload each file from a scenario folder + profile.csv
- Click Run analysis and check the Owner Brief against the expected outcome in README.md
