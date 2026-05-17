# Dental Lesion Classification using Machine Learning

## Overview
Classification of dental lesions in panoramic radiographs using Machine Learning. The project addresses a multi-class classification problem with severe class imbalance (12.3:1 ratio), covering 4 types of dental lesions across 9,244 radiographic annotations.

## Problem
Dental panoramic radiographs contain multiple types of lesions that require accurate identification. The main challenges were:
- **4 classes:** Fillings, Implants, Cavities, Impacted Teeth
- **Severe class imbalance** (12.3:1 ratio between majority and minority classes)
- Need for robust feature extraction from geometric and visual properties

## Approach
1. **Data Cleaning:** Identified and removed 39 annotation errors from the original dataset
2. **Feature Engineering:** Extracted 19 features (geometric + visual) from the radiographic data
3. **Balancing Strategies:** Tested 4 approaches — Baseline, SMOTE, Undersampling, Class Weights
4. **Modelling:** Trained and compared 5 classifiers — Random Forest, SVM, k-NN, Logistic Regression, Naive Bayes

## Results
- **Best model:** Random Forest (Baseline) with **F1-score of 0.94**
- Recall above 90% on minority classes
- Identified feature redundancies (correlation > 0.9) and optimised feature set

## Technologies
Python · scikit-learn · pandas · numpy · matplotlib · seaborn

## Context
Developed as part of the MSc in Data Engineering and Science at UTAD (University of Trás-os-Montes e Alto Douro), 2025/2026.
