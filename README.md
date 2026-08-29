# 📊 Enterprise Commercial Credit Risk & Solvability Predictor

An end-to-end **Machine Learning application for assessing business credit risk and solvability**.

This project uses an **XGBoost classification model** to evaluate business-level financial, operational, compliance, workforce, banking, and social-media characteristics and predict whether a business is **solvable / lower risk** or **unsolvable / higher risk**.

The model is integrated into an interactive **Streamlit dashboard** that provides exploratory data analysis, feature distribution visualizations, and real-time credit-risk predictions.

---

## 🚀 Live Demo

### 🌐 Streamlit Application

**Try the application here:**

👉 https://credit-risk-prediction-sandip0.streamlit.app

The deployed application allows users to:

* Explore the underlying dataset
* View dataset statistics
* Analyze feature correlations
* Visualize feature distributions
* Enter business information
* Run a real-time solvability assessment
* View the model's prediction confidence

---

## 📌 Project Overview

Assessing the creditworthiness of a business can involve many different factors, including:

* Business age
* Number of owners
* Number of employees
* Business turnover
* Business expenses
* Profit margin
* Banking maturity
* Regulatory compliance
* Workforce verification
* Formal employment ratio
* Business type
* Social-media presence

This project combines these signals into a machine-learning-based prediction system.

The goal is to provide a simple interface through which a user can enter business information and receive an immediate **credit-risk / solvability assessment**.

---

## 🎯 Key Features

### 📊 1. Exploratory Data Analysis

The Streamlit dashboard provides an overview of the dataset, including:

* Total number of records
* Number of features
* Solvability ratio
* Sample records
* Feature correlation matrix

The application uses an interactive Plotly correlation heatmap to help understand relationships between numerical variables.

---

### 📈 2. Feature Distribution Analysis

Users can select individual features and visualize their distributions according to the target variable.

This helps identify:

* Differences between solvable and unsolvable businesses
* Potentially important variables
* Outliers
* Feature distributions
* Relationships between business characteristics and solvability

---

### 🔮 3. Real-Time Prediction Engine

The application provides an interactive prediction form.

Users can enter:

| Feature                     | Description                            |
| --------------------------- | -------------------------------------- |
| Business Age                | Age of the business in years           |
| Number of Owners            | Number of business owners              |
| Compliance RNE Score        | Regulatory compliance score            |
| STEG / SONEDE Score         | Utility/payment-related score          |
| Banking Maturity Score      | Banking relationship maturity          |
| Number of Workers           | Total workers                          |
| Workers Verified CNSS Ratio | Ratio of workers verified through CNSS |
| Business Turnover           | Business turnover in TND               |
| Business Expenses           | Business expenses in TND               |
| Profit Margin               | Business profit margin                 |
| Facebook Followers          | Facebook audience size                 |
| Instagram Followers         | Instagram audience size                |
| LinkedIn Followers          | LinkedIn audience size                 |
| Posts Per Month             | Social-media activity                  |
| Formal Worker Ratio         | Ratio of formal workers                |
| Type of Business            | Business category                      |

After submitting the form, the application processes the input through the saved preprocessing components and trained machine-learning model.

---

## 🧠 Machine Learning Model

The prediction engine uses an **XGBoost classification model**.

The application loads three serialized machine-learning assets:

```text
credit_risk_model.pkl
credit_risk_scaler.pkl
credit_risk_features.pkl
```

The saved components are used to ensure that prediction-time data is transformed consistently with the data used during model development.

The application then generates:

* **Solvability prediction**
* **Prediction confidence**
* **Risk interpretation**

The model output is presented as:

### 🟢 Solvable / Lower Risk

The model predicts that the business is likely to be solvable based on the supplied characteristics.

### 🔴 Unsolvable / Higher Risk

The model predicts that the business presents higher credit-risk characteristics based on the supplied information.

> **Important:** The prediction should be treated as a machine-learning assessment rather than a definitive financial or lending decision.

---

## 🔄 Machine Learning Workflow

```text
                 Business Dataset
                        │
                        ▼
              Data Exploration
                        │
                        ▼
             Feature Preparation
                        │
                        ▼
             Feature Engineering
                        │
                        ▼
                Data Scaling
                        │
                        ▼
             XGBoost Classifier
                        │
                        ▼
              Model Evaluation
                        │
                        ▼
             Save Model Artifacts
                        │
                        ▼
              Streamlit Dashboard
                        │
                        ▼
            Real-Time Prediction
                        │
              ┌─────────┴─────────┐
              ▼                   ▼
        Solvable / Low       Unsolvable / High
             Risk                  Risk
```

---

## 🛠️ Technology Stack

| Category             | Technology                 |
| -------------------- | -------------------------- |
| Programming Language | Python                     |
| Machine Learning     | XGBoost                    |
| ML Utilities         | Scikit-learn               |
| Data Processing      | Pandas                     |
| Numerical Computing  | NumPy                      |
| Visualization        | Plotly                     |
| Model Serialization  | Joblib                     |
| Web Application      | Streamlit                  |
| Development          | Jupyter Notebook / VS Code |
| Deployment           | Streamlit Community Cloud  |

The current project dependencies include Streamlit, Pandas, Joblib, Plotly, NumPy, XGBoost, and Scikit-learn.

---

## 📂 Project Structure

```text
credit-risk-prediction/
│
├── app.py
│   └── Streamlit application
│
├── Untitled.ipynb
│   └── Machine learning development / experimentation notebook
│
├── credit_risk_model.pkl
│   └── Trained XGBoost model
│
├── credit_risk_scaler.pkl
│   └── Feature scaling object
│
├── credit_risk_features.pkl
│   └── Feature metadata used during prediction
│
├── pme_final_scored_scale10_data.csv
│   └── Dataset used by the application
│
├── requirements.txt
│   └── Python dependencies
│
└── README.md
    └── Project documentation
```

These files correspond to the current repository structure.

---

## 💻 Run the Project Locally

### 1. Clone the repository

```bash
git clone https://github.com/Sandip-0/credit-risk-prediction.git
```

### 2. Navigate to the project

```bash
cd credit-risk-prediction
```

### 3. Create a virtual environment

#### Windows

```bash
python -m venv venv
venv\Scripts\activate
```

#### macOS / Linux

```bash
python3 -m venv venv
source venv/bin/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Streamlit application

```bash
streamlit run app.py
```

The application should then open in your browser.

---

## 📦 Required Dependencies

The project currently uses:

```text
streamlit
pandas
joblib
plotly
numpy
xgboost
scikit-learn
```

These dependencies are already listed in `requirements.txt`.

---

## 📊 Dashboard Architecture

The Streamlit application is divided into three primary sections:

### 1. 📊 Exploratory Data Analysis

Provides:

* Dataset overview
* Number of rows
* Number of features
* Solvability ratio
* Sample data
* Correlation matrix

### 2. 📈 Feature Distributions

Provides an interactive feature selector and visualization of feature distributions grouped by the target variable.

### 3. 🔮 Prediction Engine

Provides an interactive form where business characteristics can be entered and passed to the trained model.

The current `app.py` implements these three tabs directly.

---

## 🔍 Prediction Process

When the user clicks **"Run Solvability Assessment"**, the application performs the following steps:

```text
User Input
    │
    ▼
Create Input DataFrame
    │
    ▼
Encode Business Type
    │
    ▼
Match Training Features
    │
    ▼
Apply Saved Scaler
    │
    ▼
XGBoost Prediction
    │
    ▼
Prediction Probability
    │
    ▼
Risk / Solvability Result
```

The application uses the saved feature list to make sure the input columns are aligned before scaling and prediction.

---

## 📈 Example Output

A prediction is presented in the application in one of two forms:

```text
🟢 Solvable / Low Risk
Confidence: XX.XX%
```

or

```text
🔴 Unsolvable / High Risk
Confidence: XX.XX%
```

The confidence value is derived from the model's predicted class probabilities.

---

## 🌍 Deployment

The application is deployed using **Streamlit**.

### Live Application

👉 https://credit-risk-prediction-sandip0.streamlit.app

### Source Code

👉 https://github.com/Sandip-0/credit-risk-prediction

---

## 🔐 Important Considerations

This project is intended for **educational, analytical, and demonstration purposes**.

The predictions should not be considered:

* A guaranteed credit decision
* Professional financial advice
* A substitute for human underwriting
* A legally binding lending assessment

Real-world credit-risk systems should additionally consider data quality, regulatory requirements, fairness, explainability, model validation, monitoring, privacy, and human review.

---

## 🚧 Future Improvements

Potential improvements include:

* [ ] Add model performance metrics such as ROC-AUC, precision, recall, and F1-score
* [ ] Add confusion matrix visualization
* [ ] Add feature-importance visualization
* [ ] Add SHAP-based model explainability
* [ ] Add downloadable prediction reports
* [ ] Add prediction history
* [ ] Add model monitoring
* [ ] Add automated data validation
* [ ] Add authentication for sensitive business data
* [ ] Improve mobile responsiveness
* [ ] Add automated CI/CD deployment
* [ ] Add unit and integration tests
* [ ] Add model versioning

---

## 👨‍💻 Author

**Sandip-0**

Machine Learning / Data Science Project

GitHub:
https://github.com/Sandip-0

---

## ⭐ Project

If you find this project useful or interesting, consider giving the repository a ⭐ on GitHub.

**GitHub Repository:**
https://github.com/Sandip-0/credit-risk-prediction

**Live Demo:**
https://credit-risk-prediction-sandip0.streamlit.app

---

## 📄 License

This project does not currently specify a license in the repository.

If you intend to allow others to freely use, modify, and distribute the project, consider adding an appropriate open-source license such as the MIT License.
