# Predicting Childhood Anemia Levels in Peru Using Machine Learning

## Overview
This project develops a Machine Learning pipeline to predict anemia severity 
(None, Mild, Moderate, Severe) in children under 5 years old using 
socioeconomic and demographic data from Peru's National Demographic and Health 
Survey (ENDES 2024). The goal is to support the Ministry of Health (MINSA) in 
designing targeted prevention campaigns at the household and district level.

## Dataset
- **Source:** ENDES 2024 — National Demographic and Health Survey, Peru (INEI)
- **Records:** ~11,500 after preprocessing (aggregated at family level)
- **Target variable:** Anemia level per WHO 2024 hemoglobin thresholds

| Class | Label | Hemoglobin (g/dL) |
|-------|-------|-------------------|
| 0 | No anemia | ≥ 11.0 |
| 1 | Mild anemia | 10.0 – 10.9 |
| 2 | Moderate anemia | 7.0 – 9.9 |
| 3 | Severe anemia | < 7.0 |

## Features
- **Socioeconomic:** wealth index, maternal education level
- **Household:** water source, sanitation, household type
- **Health:** mother's anemia level, iron consumption
- **Engineered:** composite handwashing hygiene index, 
  maximum anemia level per family

## Methodology

### Preprocessing Pipeline
1. Remove duplicates, incomplete rows, and unclassified anemia cases
2. Aggregate child-level records to family level (retain most severe case)
3. Engineer composite hygiene index and encode categorical variables
4. Impute missing values with **KNN Imputer**
5. Apply **Min-Max scaling** and outlier treatment
6. Feature selection via wrapper and filter methods (Logistic Regression)
7. Address class imbalance with **undersampling + SMOTE**

### Models
| Model | Key Configuration |
|-------|------------------|
| Logistic Regression | One-vs-Rest, L2 regularization tuned on log scale |
| Random Forest | 100 trees, RandomizedSearchCV tuning |
| Neural Network (MLP) | 3 hidden layers, Optuna optimization, dropout 0.3, Adam, 100 epochs |

## Results

| Model | Balanced Accuracy | Class 0 Recall | Class 1 Recall | Class 2 Recall |
|-------|:-----------------:|:--------------:|:--------------:|:--------------:|
| Logistic Regression | 0.43 | 0.50 | 0.29 | 0.51 |
| MLP (Neural Network) | 0.67 | 0.69 | 0.57 | 0.74 |
| **Random Forest** | **0.74** | **0.85** | **0.56** | **0.82** |

> F1-score was used as the principal comparison criterion due to class imbalance.

**Key findings:**
- **Random Forest** achieved the best balanced accuracy (0.74) and strongest 
  recall for severe anemia cases (0.82), making it the most suitable model 
  for identifying high-risk children
- **Wealth index** and **mother's anemia level** were identified as the 
  strongest predictors via feature selection
- Moderate anemia (Class 1) was the hardest to detect across all models, 
  likely due to hemoglobin overlap with adjacent classes
- Neural Networks show complementary strength for severe case detection but 
  require larger, cleaner datasets to reach their full potential

## Repository Structure
```
├── Logistic Regression/               # Model training and hyperparameter tuning & Metrics, confusion matrices, plots
├── Neural Networks/          # Model training and hyperparameter tuning & Metrics, confusion matrices, plots
    ├── data/  
├── Preprocesing/ # Cleaning, feature engineering, SMOTE
│   ├── data/  
├── results/            # Saved models, figures, evaluation outputs
└── README.md
```

## Data Access
The ENDES 2024 dataset is publicly available at 
[www.inei.gob.pe](https://www.inei.gob.pe). The Raw data is also shared in the carpet: /Preprocesing/Data

## Future Work
- Enrich dataset with clinical features (iron intake, medical history), 
  geographic variables (altitude, rurality), and contextual data 
  (healthcare access, active social programmes)
- Evaluate gradient boosting methods: XGBoost, LightGBM
- Integrate geospatial and temporal analysis across ENDES survey waves
- Build decision-support dashboards for MINSA staff with district-level 
  risk visualizations
- Improve interpretability with SHAP and LIME

## Authors
G. Zinanyuca, J. Vicente, E. Munayco, N. Tone, J. Farah  
Department of Computer Science, Pontifical Catholic University of Peru (PUCP)

## License
This project is for academic and public health research purposes.
