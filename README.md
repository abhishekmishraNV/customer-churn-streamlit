# Churn Modeling with Interpretable Logistic Regression and SHAP Analysis

[![Conference](https://img.shields.io/badge/Presented%20At-ICRTCIS%202025-blue.svg)](https://www.icrtcis.in/)
[![Python 3.10](https://img.shields.io/badge/python-3.10-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Framework-Streamlit-FF4B4B.svg)](https://streamlit.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-latest-orange.svg)](https://scikit-learn.org/)
[![SHAP](https://img.shields.io/badge/XAI-SHAP-brightgreen.svg)](https://shap.readthedocs.io/)

Official repository for the research paper **"Churn Modeling with Interpretable Logistic Regression and SHAP Analysis"** (Paper ID: 191), presented at the *6th International Conference on Recent Trends in Communication and Intelligent Systems (ICRTCIS 2025)*.

This repository delivers a fully explainable, dual-mode (online and batch) customer churn prediction framework. By fusing the statistical transparency of **Logistic Regression** with game-theoretic **SHAP (SHapley Additive exPlanations)** values, our framework bridges the operational gap between high predictive performance and business interpretability.

---

## 🎯 Key Achievements & Metrics
* **Competitive Accuracy:** Achieves an **ROC-AUC of 0.86** and a **95% overall accuracy** on the held-out test partition, reducing the classification error rate down to 5%.
* **High Operational Efficiency:** Single-customer inference executes in **< 0.1 seconds**, while the batch mode scores **7,000+ customer records in under 10 seconds**.
* **Strategic Superiority:** Outperforms standard human analyst baselines (65–75% accuracy) while guaranteeing full statistical transparency behind every retention risk flag.
* **Dual-Layer Interpretability:** Features standalone local waterfall plots for personalized customer retention alongside macro-scale global summary plots for broad marketing campaigns.

---

## 🏗️ System Architecture & Data Pipeline

The framework orchestrates an end-to-end automated machine learning pipeline optimized for telecom CRM integration:
