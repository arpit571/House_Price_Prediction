# 🏠 House Price Prediction Using Machine Learning

An end-to-end Machine Learning project that predicts residential property prices based on property characteristics using regression algorithms. The project includes data preprocessing, exploratory data analysis, model training, evaluation, and an interactive Streamlit application.

## 📌 Project Overview

Estimating property prices accurately is challenging because prices depend on several factors, including location, property area, number of rooms, construction year, furnishing status, and other amenities.

This project uses Machine Learning regression techniques to analyze these features and estimate property prices based on user-provided inputs.

The goal is to demonstrate a complete ML workflow, from raw data processing to an interactive prediction application.

## ✨ Features

- Exploratory Data Analysis (EDA)
- Data cleaning and missing-value handling
- Outlier detection and treatment
- Feature engineering
- Categorical feature encoding
- Feature scaling using StandardScaler
- Linear Regression model
- Random Forest Regression model
- Model evaluation using MAE, RMSE, and R²
- Model serialization using Joblib
- Interactive Streamlit prediction interface

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| NumPy | Numerical computations |
| Pandas | Data manipulation and analysis |
| Matplotlib | Data visualization |
| Scikit-learn | Machine Learning algorithms |
| Streamlit | Interactive web application |
| Joblib | Model serialization |
| Jupyter Notebook | Data exploration and experimentation |

## 📂 Project Structure

```text
house-price-prediction-ml/
│
├── app.py
├── streamlit_app.py
├── train_model.py
├── diagnose_predictions.py
├── check_dataset.py
│
├── dataset.csv
│
├── house_price_model.pkl
├── scaler.pkl
├── model_columns.pkl
│
├── House_Price_Project_colabnotebook.ipynb
│
├── requirements.txt
├── .gitignore
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/arpit571/house-price-prediction-ml.git
```

### 2. Navigate to the project directory

```bash
cd house-price-prediction-ml
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the environment

**Windows:**

```bash
.venv\Scripts\activate
```

**Linux / macOS:**

```bash
source .venv/bin/activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

## 🚀 Running the Project

### Train the Machine Learning Models

```bash
python train_model.py
```

This executes the training pipeline and generates the required model artifacts.

### Launch the Streamlit Application

```bash
streamlit run streamlit_app.py
```

Open the local URL displayed in your terminal to access the prediction interface.

## 🧠 Machine Learning Workflow

The project follows these steps:

1. **Data Collection:** Load the house price dataset.
2. **Data Preprocessing:** Handle missing values and clean inconsistent records.
3. **Exploratory Data Analysis:** Understand feature distributions and relationships.
4. **Feature Engineering:** Prepare numerical and categorical features.
5. **Model Training:** Train Linear Regression and Random Forest Regression models.
6. **Model Evaluation:** Evaluate performance using regression metrics.
7. **Model Persistence:** Save trained models and preprocessing objects using Joblib.
8. **Prediction:** Generate property price estimates through the Streamlit interface.

## 📊 Model Evaluation

The models are evaluated using:

- **MAE (Mean Absolute Error):** Measures average absolute prediction error.
- **RMSE (Root Mean Squared Error):** Penalizes larger prediction errors.
- **R² Score:** Measures how well the model explains the variance in the target variable.

| Model | MAE | RMSE | R² Score |
|---|---|---|---|
| Linear Regression | Add actual result | Add actual result | Add actual result |
| Random Forest | Add actual result | Add actual result | Add actual result |

*Update this table with your actual evaluation results.*

## 🔮 Future Improvements

- Hyperparameter tuning and cross-validation
- XGBoost and additional regression models
- Feature importance and SHAP explainability
- Improved model generalization
- Deployment to a cloud platform
- Enhanced visualization and prediction insights

## ⚠️ Limitations

This project uses an educational dataset and its predictions should not be treated as verified real-estate market valuations. Prediction quality depends on dataset coverage, feature quality, and model generalization.

## 👨‍💻 Author

**Arpit Upadhyay**

- GitHub: [@arpit571](https://github.com/arpit571)

---

⭐ If you find this project interesting, consider giving the repository a star!
