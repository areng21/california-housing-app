# ============================================================
#  California Housing Price Predictor — Streamlit App
# ============================================================
import streamlit as st
import pandas as pd
import pickle
import io
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import r2_score, mean_squared_error

# ── Page config ──────────────────────────────────────────────
st.set_page_config(
    page_title="California Housing Predictor",
    page_icon="🏡",
    layout="wide"
)

st.title("🏡 California Housing Price Predictor")
st.markdown("KNN Regressor with GridSearchCV hyperparameter tuning")
st.divider()

# ── Train model (cached) ─────────────────────────────────────
@st.cache_resource
def train_model():
    X, y = fetch_california_housing(return_X_y=True, as_frame=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)

    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='mean')),
        ('scaler', StandardScaler())])

    preprocessor = ColumnTransformer(transformers=[
        ('num', numeric_transformer, X.columns)])

    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('knn', KNeighborsRegressor())])

    param_grid = {
        'knn__n_neighbors': [3, 5, 7, 9],
        'knn__weights': ['uniform', 'distance'],
        'knn__p': [1, 2]}

    with st.spinner("Training model... please wait"):
        grid_search = GridSearchCV(
            estimator=pipeline,
            param_grid=param_grid,
            cv=5, scoring='r2', n_jobs=-1)
        grid_search.fit(X_train, y_train)

    best_model = grid_search.best_estimator_
    y_pred = best_model.predict(X_test)
    return best_model, X, X_test, y_test, y_pred, grid_search

model, X, X_test, y_test, y_pred, grid_search = train_model()

# ── Metrics ──────────────────────────────────────────────────
r2   = r2_score(y_test, y_pred)
mse  = mean_squared_error(y_test, y_pred)
from sklearn.metrics import root_mean_squared_error
rmse = root_mean_squared_error(y_test, y_pred)

st.subheader("Model Performance")
col1, col2, col3, col4 = st.columns(4)
col1.metric("R² Score",    f"{r2:.4f}")
col2.metric("MSE",         f"{mse:.4f}")
col3.metric("RMSE",        f"{rmse:.4f}")
col4.metric("Best CV R²",  f"{grid_search.best_score_:.4f}")

st.subheader("Best Hyperparameters")
st.json(grid_search.best_params_)
st.divider()

# ── Visualisations ───────────────────────────────────────────
st.subheader("Model Visualisations")
tab1, tab2, tab3 = st.tabs([
    "Actual vs Predicted", "Residuals", "Feature Distribution"])

with tab1:
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(y_test, y_pred, alpha=0.4, color='steelblue')
    ax.plot([y_test.min(), y_test.max()],
            [y_test.min(), y_test.max()], 'r--', lw=2)
    ax.set_xlabel("Actual Price ($100k)")
    ax.set_ylabel("Predicted Price ($100k)")
    ax.set_title("Actual vs Predicted House Prices")
    st.pyplot(fig)

with tab2:
    residuals = y_test - y_pred
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(y_pred, residuals, alpha=0.4, color='coral')
    ax.axhline(0, color='red', linestyle='--', lw=2)
    ax.set_xlabel("Predicted Price")
    ax.set_ylabel("Residuals")
    ax.set_title("Residual Plot")
    st.pyplot(fig)

with tab3:
    feature = st.selectbox("Select a feature to explore", X.columns)
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.histplot(X[feature], kde=True, ax=ax, color='steelblue')
    ax.set_title(f"Distribution of {feature}")
    st.pyplot(fig)

st.divider()

# ── Sidebar — live prediction ────────────────────────────────
st.sidebar.header("🔮 Predict House Price")
st.sidebar.markdown("Adjust the sliders to predict a house price")

input_data = {}
for col in X.columns:
    min_v  = float(X[col].min())
    max_v  = float(X[col].max())
    mean_v = float(X[col].mean())
    input_data[col] = st.sidebar.slider(
        col, min_v, max_v, mean_v)

if st.sidebar.button("Predict Price"):
    input_df = pd.DataFrame([input_data])
    prediction = model.predict(input_df)[0]
    st.sidebar.success(
        f"Predicted Price: ${prediction * 100_000:,.0f}")

st.sidebar.divider()

# ── Download model ───────────────────────────────────────────
st.subheader("Download Trained Model")
buffer = io.BytesIO()
pickle.dump(model, buffer)
st.download_button(
    label="Download model (.pkl)",
    data=buffer.getvalue(),
    file_name="california_knn_pipeline.pkl",
    mime="application/octet-stream"
)
