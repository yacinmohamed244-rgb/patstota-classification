import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix

# Page Configuration
st.set_page_config(
    page_title="No-Code ML Classification Studio",
    page_icon="🌸",
    layout="wide"
)

st.title("🌸 No-Code Machine Learning Classification Studio")
st.markdown("""
Welcome! This app allows non-technical users to build, evaluate, and test machine learning models without writing code.
Simply upload your dataset or use the default Iris dataset, configure parameters in the sidebar, and interact with the visual results.
""")

# 1. Sidebar - Data Upload & Selection
st.sidebar.header("1. Upload Data")
uploaded_file = st.sidebar.file_uploader("Upload CSV file", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.sidebar.success("Custom CSV uploaded successfully!")
else:
    st.sidebar.info("💡 Using built-in Iris dataset demo.")
    from sklearn.datasets import load_iris
    iris = load_iris(as_frame=True)
    df = iris.frame
    df.columns = [c.replace(" (cm)", "") for c in df.columns]

# 2. Sidebar - Target & Feature Selection
st.sidebar.header("2. Target & Features")
all_columns = df.columns.tolist()
target_column = st.sidebar.selectbox("Select Target Variable (Label)", all_columns, index=len(all_columns)-1)
feature_columns = st.sidebar.multiselect(
    "Select Feature Variables (Inputs)",
    [c for c in all_columns if c != target_column],
    default=[c for c in all_columns if c != target_column]
)

# 3. Sidebar - Algorithm Selection & Hyperparameters
st.sidebar.header("3. Algorithm & Hyperparameters")
algorithm = st.sidebar.selectbox(
    "Select Algorithm",
    ["Decision Tree", "Logistic Regression", "K-Nearest Neighbors (KNN)"]
)

test_size = st.sidebar.slider("Test Split Ratio (%)", 10, 50, 30) / 100.0
random_state = st.sidebar.number_input("Random Seed", value=42, step=1)

if algorithm == "Decision Tree":
    criterion = st.sidebar.selectbox("Criterion", ["gini", "entropy"])
    max_depth = st.sidebar.slider("Max Depth", 1, 15, 3)
    model = DecisionTreeClassifier(criterion=criterion, max_depth=max_depth, random_state=random_state)

elif algorithm == "Logistic Regression":
    c_val = st.sidebar.number_input("Regularization Strength (C)", value=1.0, min_value=0.01, step=0.1)
    max_iter = st.sidebar.number_input("Max Iterations", value=200, step=10)
    model = LogisticRegression(C=c_val, max_iter=max_iter, random_state=random_state)

elif algorithm == "K-Nearest Neighbors (KNN)":
    n_neighbors = st.sidebar.slider("Number of Neighbors (K)", 1, 15, 5)
    model = KNeighborsClassifier(n_neighbors=n_neighbors)

# Main Navigation Tabs
tab1, tab2, tab3, tab4 = st.tabs(["📊 Data Overview & EDA", "⚙️ Preprocessing", "🚀 Model Training & Metrics", "🔮 Predict Custom Samples"])

# TAB 1: DATA OVERVIEW & EDA
with tab1:
    st.header("Exploratory Data Analysis (EDA)")
    
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Data Preview")
        st.dataframe(df.head(10), use_container_width=True)
    
    with col2:
        st.subheader("Summary Statistics")
        st.dataframe(df.describe(), use_container_width=True)

    st.subheader("Data Visualizations")
    col_v1, col_v2 = st.columns(2)
    
    with col_v1:
        st.write("**Feature Correlation Heatmap**")
        numeric_df = df.select_dtypes(include=[np.number])
        if not numeric_df.empty:
            fig, ax = plt.subplots(figsize=(6, 4))
            sns.heatmap(numeric_df.corr(), annot=True, fmt=".2f", cmap="viridis", ax=ax)
            st.pyplot(fig)
        else:
            st.warning("No numeric columns available for correlation matrix.")

    with col_v2:
        st.write("**Target Distribution**")
        fig, ax = plt.subplots(figsize=(6, 4))
        df[target_column].value_counts().plot(kind="bar", ax=ax, color="#4C72B0")
        ax.set_ylabel("Count")
        st.pyplot(fig)

# TAB 2: PREPROCESSING
with tab2:
    st.header("Data Cleaning & Preprocessing")
    
    if feature_columns:
        selected_cols = feature_columns + [target_column]
        missing_counts = df[selected_cols].isnull().sum()
        st.write("**Missing Values Check:**")
        st.dataframe(missing_counts.to_frame(name="Missing Values"), use_container_width=True)
        
        if missing_counts.sum() > 0:
            st.warning("⚠️ Missing values detected in selected columns. Rows with missing values will be automatically dropped during model training.")
        else:
            st.success("✅ No missing values detected in the selected features and target.")
    else:
        st.warning("Please select at least one feature column in the sidebar.")

# TAB 3: MODEL TRAINING & METRICS
with tab3:
    st.header("Model Performance & Metrics")
    
    if not feature_columns:
        st.error("Please select feature columns in the sidebar to proceed with model training.")
    else:
        clean_df = df[feature_columns + [target_column]].dropna()
        X = clean_df[feature_columns]
        y = clean_df[target_column]

        if y.dtype == 'object':
            y = y.astype('category').cat.codes

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )

        scaler = StandardScaler()
        if algorithm in ["Logistic Regression", "K-Nearest Neighbors (KNN)"]:
            X_train_proc = scaler.fit_transform(X_train)
            X_test_proc = scaler.transform(X_test)
        else:
            X_train_proc, X_test_proc = X_train, X_test

        model.fit(X_train_proc, y_train)
        y_pred = model.predict(X_test_proc)

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
        rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)

        m1, m2, m3 = st.columns(3)
        m1.metric("Accuracy Score", f"{acc:.2%}")
        m2.metric("Precision (Weighted)", f"{prec:.2%}")
        m3.metric("Recall (Weighted)", f"{rec:.2%}")

        st.subheader("Confusion Matrix")
        cm = confusion_matrix(y_test, y_pred)
        fig_cm, ax_cm = plt.subplots(figsize=(5, 3))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax_cm)
        ax_cm.set_xlabel("Predicted Label")
        ax_cm.set_ylabel("True Label")
        st.pyplot(fig_cm)

# TAB 4: PREDICT CUSTOM SAMPLES
with tab4:
    st.header("Predict on Custom Inputs")
    st.markdown("Use the controls below to configure feature values and run live predictions.")

    if feature_columns:
        input_values = {}
        input_cols = st.columns(2)

        for idx, col in enumerate(feature_columns):
            if np.issubdtype(df[col].dtype, np.number):
                min_v = float(df[col].min())
                max_v = float(df[col].max())
                mean_v = float(df[col].mean())
                with input_cols[idx % 2]:
                    input_values[col] = st.slider(f"{col}", min_v, max_v, mean_v)
            else:
                unique_vals = df[col].unique().tolist()
                with input_cols[idx % 2]:
                    input_values[col] = st.selectbox(f"{col}", unique_vals)

        input_df = pd.DataFrame([input_values])
        st.subheader("Configured Input Sample")
        st.dataframe(input_df, use_container_width=True)

        if st.button("Run Prediction", type="primary"):
            if algorithm in ["Logistic Regression", "K-Nearest Neighbors (KNN)"]:
                processed_input = scaler.transform(input_df)
                prediction = model.predict(processed_input)
            else:
                prediction = model.predict(input_df)

            st.success(f"**Predicted Target ({target_column}):** `{prediction[0]}`")
