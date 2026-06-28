# LazyWave Retuned Project Notes

## Updated Project Focus

LazyWave is retuned as an AI-native 5G/LTE network intelligence and RF optimization platform. The system remains the same working Streamlit + Python prototype, but the narrative, dashboard, reporting, and technical explanation now focus more strongly on computational intelligence algorithms, mathematical interpretation, RF troubleshooting, and executive-level reporting.

## Main Intelligence Layers

1. Field data ingestion from TEMS Pocket-style CSV logs.
2. RF/KPI preprocessing and feature standardization.
3. QoE/KQI scoring using weighted RF and QoS indicators.
4. Computational intelligence classification using Random Forest, Neural Network / MLP, and SVM.
5. RF expert-rule interpretation for coverage, interference, capacity, latency, and mobility issues.
6. Optimization recommendation prioritization.
7. LazyWave AI chatbot explanation.
8. Professional PDF reporting with algorithm interpretation and predictive way-forward.

## RF and RAN Investigation Coverage

LazyWave is positioned to support:

- Drive test analysis
- Field measurement data interpretation
- KPI, KQI, coverage, and quality reporting
- Throughput, latency, and handover investigation
- Dropped call and session-failure analysis
- 5G validation
- RAN performance validation
- Root-cause investigation
- Executive-level performance reporting
- Optimization action prioritization

## Algorithm Comparison Emphasis

### Random Forest

Random Forest is the strongest model in the current prototype because 5G RF quality classification is highly threshold-driven. RF optimization often uses engineering rules such as low RSRP for coverage weakness, low SINR for interference, and good RF with low throughput for congestion. Random Forest learns these tree-like relationships well.

### Neural Network / MLP

The Neural Network model is useful for learning non-linear combinations of RF and QoS symptoms. It can learn cases where a single KPI is not enough to decide the condition, such as medium RSRP combined with weak SINR, high latency, and low throughput.

### Support Vector Machine

SVM provides a maximum-margin mathematical classifier and acts as a strong benchmark model. With the RBF kernel, it separates non-linear RF quality regions between Excellent, Good, Fair, and Poor samples.

## Professional Interpretation

The dashboard now emphasizes interpretation, not only charts. The system explains why a sample is poor, what RF symptom caused the issue, which algorithm classified it, and which optimization action should be prioritized.

## Frontend Retune

The UI is redesigned with a cleaner, light professional network-intelligence style inspired by modern telecom analytics dashboards: KPI cards, white panels, blue accents, operator benchmark cards, zonal issue map, model comparison, technical/math explanation, and executive PDF reporting.
