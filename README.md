# Medical Insurance Cost Prediction using Multiple Linear Regression

## Objective

This project aims to develop a **Multiple Linear Regression** model to predict **medical insurance charges** based on an individual's demographic and health-related information. The model estimates insurance costs using features such as **age, sex, BMI, number of children, smoking status, and residential region**. It demonstrates a complete machine learning workflow, from data preprocessing and exploratory data analysis to model training, evaluation, and interpretation.

---

## Dataset Link

**Medical Cost Personal Insurance Dataset**

**Kaggle Dataset:**
https://www.kaggle.com/datasets/mirichoi0218/insurance

The dataset contains **1,338 records** with **6 input features** and **1 target variable (Charges)**.

### Features

* Age
* Sex
* BMI (Body Mass Index)
* Children
* Smoker
* Region
* Charges *(Target Variable)*

---

## Libraries Used

* Python
* Pandas
* NumPy
* Matplotlib
* Seaborn
* Scikit-learn

---

## Methodology

The project follows the standard machine learning pipeline:

1. Data Collection
2. Data Exploration
3. Exploratory Data Analysis (EDA)
4. Data Visualization
5. Data Preprocessing
6. Feature Encoding using One-Hot Encoding
7. Train-Test Split
8. Multiple Linear Regression Model Training
9. Model Prediction
10. Model Evaluation
11. Feature Importance Analysis

---

## Results

The Multiple Linear Regression model achieved the following performance metrics:

| Metric                             |       Value |
| ---------------------------------- | ----------: |
| **R² Score**                       |  **0.7836** |
| **Mean Absolute Error (MAE)**      | **4181.19** |
| **Root Mean Squared Error (RMSE)** | **5796.28** |

The model explains approximately **78.36%** of the variance in medical insurance charges, indicating good predictive performance. These results demonstrate that Multiple Linear Regression provides a reliable baseline model for insurance cost prediction.

---

## Visualizations

The project generates the following visualizations to better understand the dataset and evaluate model performance:

* Distribution of Numerical Features
* Correlation Heatmap
* Distribution of Insurance Charges
* Age vs Insurance Charges
* BMI vs Insurance Charges
* Smoker vs Insurance Charges
* Region vs Insurance Charges
* Children vs Insurance Charges
* Actual vs Predicted Values
* Residual Plot
* Feature Importance (Regression Coefficients)

All generated plots are automatically saved inside the **images/** folder.

---

## Project Structure

```text
medical-insurance-cost-prediction
│
├── dataset/
│   └── insurance.csv
│
├── images/
│
├── Assignment-1.py
├── requirements.txt
├── README.md
└── .gitignore
```

> **Note:** The dataset is **not included** in this repository. Please download **insurance.csv** from the Kaggle link provided above and place it inside the **dataset/** folder before running the project.

---

## How to Run the Project

### 1. Clone this repository

```bash
git clone https://github.com/chouhanshaktiraj-netizen/medical-insurance-cost-prediction.git
```

### 2. Navigate to the project directory

```bash
cd medical-insurance-cost-prediction
```

### 3. Install the required dependencies

```bash
pip install -r requirements.txt
```

### 4. Download the dataset

Download the dataset from the Kaggle link above and place **insurance.csv** inside the **dataset/** folder.

Directory structure:

```text
dataset/
└── insurance.csv
```

### 5. Run the project

```bash
python Assignment-1.py
```

---

## Conclusion

This project demonstrates how **Multiple Linear Regression** can be effectively applied to predict medical insurance charges using demographic and health-related information.

The model achieved an **R² Score of 0.7836**, indicating good predictive capability on the given dataset. The analysis shows that **smoking status** has the greatest impact on insurance charges, followed by **BMI** and **age**.

Overall, this project provides a simple yet effective approach for insurance cost prediction and serves as a strong foundation for exploring more advanced machine learning models in the future.

---

## Author

**Shaktiraj Singh Chouhan**

Integrated M.Tech in Artificial Intelligence
VIT Bhopal University
GitHub: https://github.com/chouhanshaktiraj-netizen
