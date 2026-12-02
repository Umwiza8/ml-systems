# MACHINE LEARNING LAB PROJECT PROPOSAL

## Project Title
**Development and Optimization of a Lightweight AI-Based Sales Analysis and Demand Forecasting System for Small Businesses**

**Student Name:** Umwiza Elizabeth Habimana  
**Student ID:** 70884

### 1. Problem Statement

Small and medium-sized businesses generate daily sales data through their purchasing and selling activities. However, many business owners rely on manual records or basic spreadsheets to monitor sales, manage inventory and make purchasing decisions.

Without proper data analysis, it can be difficult to identify best-selling products, recognize changes in customer demand, predict future sales and determine which products need restocking.

This project proposes the development of a lightweight machine learning system that analyzes historical sales data, identifies sales patterns and predicts future product demand. The system aims to help small business owners better understand their sales performance and make more informed inventory and purchasing decisions.

### 2. Dataset

- **Dataset Name:** Online Retail II
- **Source:** UCI Machine Learning Repository
- **Dataset Link:** https://archive.ics.uci.edu/dataset/502/online+retail+ii
- **Dataset Size:** Approximately 1,067,371 transaction records.
- **Input Features:** Product identifiers, quantities sold, transaction dates, unit prices and other transaction information.
- **Target Variable:** Future product demand, represented by the quantity of products sold over a defined prediction period.
- **Data Preparation:** Transaction records will be cleaned, aggregated into daily or weekly product sales and transformed into time-based features for machine learning.

The dataset provides historical retail transaction information that can be used to investigate sales trends and develop demand forecasting models.

### 3. Project Objectives

1. Collect, clean and preprocess historical retail transaction data.
2. Analyze sales patterns and identify product performance trends.
3. Develop machine learning models to predict future product demand.
4. Investigate model optimization techniques, including pruning and INT8 quantization.
5. Compare the predictive performance and computational efficiency of original and optimized models.
6. Demonstrate how demand predictions can support inventory planning and business purchasing decisions.

### 4. Machine Learning Approach

The project will investigate and compare different approaches to sales forecasting.

**Proposed models:**

- Naive forecasting baseline.
- Random Forest Regressor.
- XGBoost Regressor.
- Lightweight Neural Network.

Historical sales quantities and time-based features will be used to predict future product demand.

The models will be evaluated using time-based training, validation and testing splits to ensure that future information does not leak into the training process.

### 5. Model Optimization Strategy

After developing and evaluating the baseline models, optimization techniques will be investigated to reduce computational requirements.

The proposed techniques include:

- **Model Pruning:** Removing less important neural network connections to investigate reductions in model size and computational requirements.
- **INT8 Quantization:** Reducing neural network weight precision from floating-point representation to 8-bit integer representation where supported.
- **Performance Comparison:** Measuring the effects of optimization on forecasting performance, model size, inference latency and memory consumption.

The objective is to determine whether a lightweight forecasting model can maintain acceptable predictive performance while requiring fewer computational resources.

### 6. Evaluation Metrics

The project will use the following metrics:

**Predictive Performance:**
- Mean Absolute Error (MAE).
- Root Mean Squared Error (RMSE).
- Weighted Absolute Percentage Error (WAPE).

**Computational Performance:**
- Model size on disk (MB).
- Single-sample inference latency (ms).
- Memory consumption.
- Compression percentage.

The original and optimized models will be evaluated using the same test dataset and hardware environment.

### 7. Proposed Technologies

- Programming Language: Python.
- Data Processing: Pandas and NumPy.
- Machine Learning: Scikit-learn and XGBoost.
- Deep Learning: PyTorch.
- Model Optimization: PyTorch pruning and quantization tools.
- Visualization: Matplotlib and Seaborn.

### 8. Expected Outcomes

The project is expected to produce:

1. A prepared dataset suitable for sales demand forecasting.
2. Trained machine learning models capable of predicting future product demand.
3. A comparison of different forecasting approaches.
4. An optimized neural network using pruning and INT8 quantization.
5. Experimental results demonstrating the relationship between model size, inference speed and prediction accuracy.
6. A practical demonstration of how machine learning can help small businesses understand sales patterns and make better inventory decisions.

### 9. Project Scope

The project will focus primarily on historical sales analysis, product demand forecasting and machine learning model optimization.

A simple demonstration of how predictions can support inventory and purchasing decisions may also be included. The project will not attempt to develop a complete point-of-sale or accounting management system.