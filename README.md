# 🚗 Car Price Prediction (Linear Regression from Scratch)

An end-to-end Machine Learning regression project that predicts car prices (MSRP) based on vehicle specifications, engine performance, and categorical attributes. The Linear Regression and Ridge Regression (L2 regularization) models are implemented **from scratch using pure NumPy** via the Normal Equation, without relying on high-level ML libraries like `scikit-learn`.

---

## 📌 Table of Contents
- [Dataset Overview](#-dataset-overview)
- [Project Workflow & Methodology](#-project-workflow--methodology)
- [Feature Engineering & Model Progression](#-feature-engineering--model-progression)
- [Tech Stack](#-tech-stack)
- [How to Run Locally](#-how-to-run-locally)
- [Acknowledgments & References](#-acknowledgments--references)

---

## 📊 Dataset Overview
The dataset contains **11,914 records** and **16 features** covering various car makes, models, and specifications:
- **Target Variable:** `msrp` (renamed to `price`), transformed using $\log(\text{price} + 1)$ (`np.log1p`) to handle right-skewness and normalize the target distribution.
- **Numerical Features:** `engine_hp`, `engine_cylinders`, `highway_mpg`, `city_mpg`, `popularity`, and `year`.
- **Categorical Features:** `make`, `model`, `engine_fuel_type`, `transmission_type`, `driven_wheels`, `market_category`, `vehicle_size`, `vehicle_style`, and `number_of_doors`.

---

## ⚙️ Project Workflow & Methodology

1. **Exploratory Data Analysis (EDA) & Data Cleaning:**
   - Standardized column names and string values to lowercase with underscores (`_`).
   - Analyzed price distribution and reduced skewness using logarithmic transformation (`np.log1p`).
   - Inspected missing values and handled `NaN` entries using mean imputation inside the feature preparation pipeline.

2. **Reproducible Data Splitting:**
   - Shuffled the dataset with a fixed random seed (`np.random.seed(2)`) and split it into **60% Training**, **20% Validation**, and **20% Testing** sets.

3. **Model Implementation from Scratch (NumPy):**
   - **Ordinary Least Squares (OLS):** Implemented the Normal Equation $w = (X^T X)^{-1} X^T y$ to compute bias ($w_0$) and feature weights ($w$).
   - **Ridge Regression (L2 Regularization):** Extended the Normal Equation to $w = (X^T X + rI)^{-1} X^T y$ to prevent numerical instability and weight explosion caused by collinearity in one-hot encoded features.
   - **Evaluation Metric:** Used Root Mean Squared Error (**RMSE**) across training, validation, and test sets.

---

## 📈 Feature Engineering & Model Progression

The model was iteratively improved by engineering domain-specific and one-hot encoded features, followed by hyperparameter tuning for regularization (`r`):

| Iteration | Features Included | Regularization (`r`) | Notes / Impact |
| :--- | :--- | :---: | :--- |
| **1. Baseline Model** | `engine_hp`, `engine_cylinders`, `highway_mpg`, `city_mpg`, `popularity` | `0.0` | Initial numerical baseline |
| **2. Age Feature** | Baseline + `age` (`2017 - year`) | `0.0` | Significant drop in validation RMSE |
| **3. Doors & Top Makes** | Age + `number_of_doors` (2, 3, 4) + Top 5 car `make` | `0.0` | Captured brand and body basics |
| **4. Fuel & Transmission** | Previous + `engine_fuel_type` + `transmission_type` | `0.0` | Improved vehicle configuration signal |
| **5. Full Categorical Encoding** | Previous + `driven_wheels`, `market_category`, `vehicle_size`, `vehicle_style` | `0.0` | Caused large unstable weights without regularization |
| **6. Tuned Ridge Model (Final)** | All engineered numerical & categorical features | **`0.1`** | Stabilized weights and achieved best generalization on validation & test sets |

- **Hyperparameter Tuning:** Tested `r` across `[1e-6, 1e-4, 1e-3, 0.01, 0.1, 1, 5, 10]`, selecting `r = 0.1` for final evaluation on the unseen **test set** and single-car price inference (`np.expm1`).

---

## 🛠️ Tech Stack
- **Language:** Python 3
- **Data Manipulation & Math:** `NumPy`, `Pandas`
- **Visualization:** `Matplotlib`, `Seaborn`
- **Environment:** Jupyter Notebook (`code.ipynb`)

---

## 🚀 How to Run Locally

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/DareenMosa/Car-price-ML-project.git](https://github.com/DareenMosa/Car-price-ML-project.git)
   cd Car-price-ML-project
   ```

2. **Install required dependencies:**
   ```bash
   pip install numpy pandas matplotlib seaborn jupyter
   ```

3. **Run the notebook:**
   Open `code.ipynb` in Jupyter Notebook or VS Code and run all cells sequentially.

---

## 📚 Acknowledgments & References
- **Dataset Source:** [Car Features and MSRP](https://www.kaggle.com/datasets/CooperUnion/cardataset), accessed via [Alexey Grigorev's ML Bookcamp Repository](https://github.com/alexeygrigorev/mlbookcamp-code/tree/master/chapter-02-car-price).
- **Methodology Reference:** Inspired by *Machine Learning Bookcamp* / *ML Zoomcamp* by Alexey Grigorev.
