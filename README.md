# 🎓 Student Pass-or-Fail Predictor

A machine learning web application built using Python, Scikit-learn and Streamlit.

This application predicts whether a student is likely to pass or fail based on study habits and academic performance.

It is an educational project using synthetic student data. It demonstrates how machine learning can be used to make predictions through a simple interactive web application.

## 🚀 Demo App

[Open Student Pass-or-Fail Predictor](ADD_YOUR_STREAMLIT_APP_LINK_HERE)

## 💻 Technologies Used

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Joblib
- Logistic Regression

## 📊 About the Model

The application uses a Logistic Regression model trained on 400 synthetic student records.

### Input Features

- Study hours per week
- Attendance percentage
- Sleep hours
- Practice tests taken
- Previous score

### Model Performance

| Metric | Result |
|---|---:|
| Accuracy | 90% |
| Precision for fail | 85.7% |
| Recall for fail | 66.7% |
| Baseline accuracy | 77.5% |

## 🛠️ How to Run the Application

1. Download or clone this repository.
2. Install Python 3.10 or newer.
3. Create a virtual environment:

```bash
python -m venv .venv
```

4. Activate the environment:

```bash
.venv\Scripts\activate
```

5. Install dependencies:

```bash
pip install -r requirements.txt
```

6. Train the model:

```bash
python train_model.py
```

7. Run the Streamlit application:

```bash
streamlit run app.py
```

## 📁 Project Structure

```text
student-pass-fail-predictor/
│
├── app.py
├── app_gradio.py
├── train_model.py
├── requirements.txt
├── ml_student_scores_v1.csv
├── model-report.pdf
├── README.md
├── model.joblib
└── model_info.json
```

## ⚠️ Limitations and Responsible Use

- The dataset contains synthetic practice data.
- The model may make incorrect predictions.
- It misses approximately 33.3% of failing students in the test set.
- It should not be used to grade, admit or reject real students.
- Predictions should only be used for educational demonstration.

## 📄 Model Report

See [model-report.pdf](model-report.pdf) for information about the dataset, performance, weaknesses, fairness concerns and safe use.

## 📚 Further Reading

- [Streamlit Documentation](https://docs.streamlit.io/)
- [Scikit-learn Documentation](https://scikit-learn.org/)
- [Python Documentation](https://docs.python.org/3/)

## 👩‍💻 Project Purpose

This project was developed as part of the Workora AI & Machine Learning internship practice, Task 7: AI Mini-App with a Model Report.
