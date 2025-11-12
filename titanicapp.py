import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import joblib
import io

st.set_page_config(page_title="Titanic ML Dashboard", layout="wide")
st.title("🚢 Titanic Survival Prediction Dashboard")

# --- Data Upload ---
uploaded_file = st.file_uploader("Upload Titanic CSV file", type=["csv"])
if uploaded_file:
    df = pd.read_csv(uploaded_file)
else:
    df = pd.read_csv("https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv")
    st.info("Using default Titanic dataset.")

# --- Data Cleaning ---
df.drop(columns=['Cabin', 'Ticket', 'Name', 'PassengerId'], inplace=True, errors='ignore')
df['Age'].fillna(df['Age'].mean(), inplace=True)
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)

df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})
df['Embarked'] = df['Embarked'].map({'S': 0, 'C': 1, 'Q': 2})

# --- EDA ---
if st.checkbox("🔍 Show Data & EDA"):
    st.subheader("Dataset Overview")
    st.write(df.head())

    st.subheader("Class Distribution")
    fig, ax = plt.subplots()
    sns.countplot(x='Survived', data=df, ax=ax)
    st.pyplot(fig)

    st.subheader("Heatmap")
    fig, ax = plt.subplots()
    sns.heatmap(df.corr(), annot=True, cmap='coolwarm', ax=ax)
    st.pyplot(fig)

# --- Split ---
X = df.drop("Survived", axis=1)
y = df["Survived"]

test_size = st.slider("Select Test Size", 0.1, 0.5, 0.2)
random_state = 42
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)

# --- Train/Test Visualization ---
if st.checkbox("📊 Train/Test Split Visualization"):
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    sns.countplot(x=y_train, ax=axs[0])
    axs[0].set_title("Train Distribution")
    sns.countplot(x=y_test, ax=axs[1])
    axs[1].set_title("Test Distribution")
    st.pyplot(fig)

# --- Hyperparameters ---
st.sidebar.subheader("Model & Hyperparameters")
model_type = st.sidebar.selectbox("Choose Model", ["Logistic Regression", "Random Forest", "SVM"])

if model_type == "Logistic Regression":
    C = st.sidebar.slider("Regularization Strength (C)", 0.01, 10.0, 1.0)
    model = LogisticRegression(C=C, max_iter=200)
elif model_type == "Random Forest":
    n_estimators = st.sidebar.slider("n_estimators", 10, 200, 100)
    model = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state)
else:
    kernel = st.sidebar.selectbox("Kernel", ["linear", "rbf", "poly"])
    model = SVC(kernel=kernel)

# --- Train Button ---
if st.button("🚂 Train Model"):
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    st.success(f"✅ Accuracy: {acc:.2f}")

    # --- Confusion Matrix ---
    st.subheader("📌 Confusion Matrix")
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots()
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    st.pyplot(fig)

    # --- Classification Report ---
    st.subheader("📄 Classification Report")
    report = classification_report(y_test, y_pred, output_dict=True)
    st.dataframe(pd.DataFrame(report).transpose())

    # --- Save Model ---
    joblib.dump(model, "titanic_model.pkl")
    st.success("✅ Model saved as titanic_model.pkl")

# --- Load Model & Predict ---
if st.button("📤 Load Saved Model and Predict"):
    try:
        loaded_model = joblib.load("titanic_model.pkl")
        y_pred_loaded = loaded_model.predict(X_test)
        st.success("Model loaded and prediction completed!")
        st.write(pd.DataFrame({"Actual": y_test.values, "Predicted": y_pred_loaded}))
    except:
        st.error("❌ Model file not found!")

# --- Download Predictions ---
if st.checkbox("⬇️ Download Predictions"):
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    result_df = pd.DataFrame({'Actual': y_test, 'Predicted': y_pred})
    csv = result_df.to_csv(index=False)
    st.download_button("Download as CSV", data=csv, file_name="predictions.csv", mime="text/csv")

# --- SHAP or LIME Explanation (Simulated) ---
if st.checkbox("🧠 Explain Prediction (Simulated)"):
    st.markdown("In real app, we'd use SHAP or LIME. Example:")
    st.write("Passenger likely survived because they were female (Sex=1), embarked from Cherbourg (Embarked=1), and had Pclass=1.")

# --- Accuracy Comparison ---
if st.checkbox("📈 Compare Model Accuracy"):
    models = {
        "Logistic Regression": LogisticRegression(max_iter=200),
        "Random Forest": RandomForestClassifier(),
        "SVM": SVC()
    }
    scores = {}
    for name, m in models.items():
        m.fit(X_train, y_train)
        y_pred = m.predict(X_test)
        scores[name] = accuracy_score(y_test, y_pred)
    fig, ax = plt.subplots()
    ax.bar(scores.keys(), scores.values())
    ax.set_ylabel("Accuracy")
    st.pyplot(fig)
