import streamlit as st
from sklearn.datasets import load_iris
from sklearn.model_selection import GridSearchCV
from sklearn.svm import SVC
import numpy as np

st.title("SVC Hyperparameter Tuning App")

# Load Dataset
X, y = load_iris(return_X_y=True)

st.write("Dataset: Iris")
st.write("Total Samples:", X.shape[0])

# Sidebar Inputs
st.sidebar.header("Select Hyperparameters")

C_values = st.sidebar.multiselect(
    "Select C values",
    [0.1, 1, 10],
    default=[0.1, 1, 10]
)

kernel_values = st.sidebar.multiselect(
    "Select Kernel",
    ["linear", "rbf"],
    default=["linear", "rbf"]
)

gamma_values = st.sidebar.multiselect(
    "Select Gamma",
    ["scale", "auto"],
    default=["scale", "auto"]
)

if st.button("Run GridSearchCV"):

    model = SVC()

    param_grid = {
        'C': C_values,
        'kernel': kernel_values,
        'gamma': gamma_values
    }

    grid = GridSearchCV(model, param_grid, cv=5)
    grid.fit(X, y)

    st.success("Tuning Completed!")

    st.write("### Best Parameters:")
    st.write(grid.best_params_)

    st.write("### Best Accuracy:")
    st.write(round(grid.best_score_, 4))