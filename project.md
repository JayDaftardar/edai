1
PROJECT DESCRIPTION
Project 8 — LearnPulse
Student Learning Risk & Intervention Intelligence
Complexity: Intermediate
Problem Statement
Academic difficulty is often detected only after examinations.
Develop a system that combines attendance, assessments, assignment completion
and learning activity to identify students who may need academic support.
The system must support teachers and must not automatically label or penalise
students.
Example
A student has reasonable attendance but falling quiz scores and repeated late
submissions.
The model detects increasing academic risk.
Features
● Student data integration.
● Progress dashboard.
● Risk prediction.
● Subject-level trends.
● Explainable factors.
● Intervention recommendation.
● Faculty feedback.
● Bias monitoring.
Data
Synthetic college data and public educational analytics datasets.
AI
Classification, regression, clustering and SHAP.
2
PROJECT DESCRIPTION
Architecture
Academic sources → ETL → PostgreSQL → ML feature pipeline → risk model →
FastAPI → faculty dashboard.
Stack
Python, SQL, Pandas, scikit-learn, XGBoost, SHAP, Streamlit/Power BI.
Challenges
Bias, privacy, explainability, limited datasets and responsible use.
MVP
Predict risk using at least four academic indicators and provide explainable
predictions.
Enhancements
Personalised learning recommendations, time-series progress and intervention
effectiveness tracking.
