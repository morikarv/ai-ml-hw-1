from pathlib import Path
import pickle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

MODEL_PATH = Path(__file__).parent / "model.pickle"
DATA_PATH = Path(__file__).parent / "cars_train_clean.csv"


@st.cache_resource
def load_model():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


if not MODEL_PATH.exists():
    st.error("Нет файла model.pickle. Сначала выполните ноутбук.")
    st.stop()

model = load_model()
features = list(model.feature_names_in_)

st.title("Предсказание стоимости автомобиля")
st.caption("Ridge-регрессия на данных об автомобилях.")

tab_eda, tab_pred, tab_weights = st.tabs(["EDA", "Прогноз", "Веса модели"])

with tab_eda:
    if not DATA_PATH.exists():
        st.warning("Нет файла cars_train_clean.csv для графиков EDA.")
    else:
        df = load_data()
        st.write(f"Размер обучающей выборки: {df.shape[0]} строк, {df.shape[1]} столбцов.")

        st.subheader("Распределение цены")
        log_scale = st.checkbox("Логарифмическая шкала (log10)", value=True)
        fig, ax = plt.subplots()
        values = np.log10(df["selling_price"]) if log_scale else df["selling_price"]
        sns.histplot(values, bins=40, kde=True, ax=ax)
        ax.set_xlabel("log10(selling_price)" if log_scale else "selling_price")
        st.pyplot(fig)
        plt.close(fig)

        st.subheader("Корреляции числовых признаков")
        fig, ax = plt.subplots(figsize=(7, 5))
        sns.heatmap(df.corr(numeric_only=True), annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
        st.pyplot(fig)
        plt.close(fig)

        st.subheader("Цена по категориям (violinplot)")
        cat_col = st.selectbox("Признак", ["transmission", "fuel", "seller_type", "owner"])
        order = df.groupby(cat_col)["selling_price"].median().sort_values(ascending=False).index
        fig, ax = plt.subplots(figsize=(8, 4))
        sns.violinplot(x=df[cat_col], y=np.log10(df["selling_price"]), order=order, inner="quartile", cut=0, ax=ax)
        ax.set_ylabel("log10(selling_price)")
        st.pyplot(fig)
        plt.close(fig)

with tab_pred:
    st.subheader("Прогноз для одного автомобиля")
    with st.form("car"):
        left, right = st.columns(2)
        with left:
            year = st.number_input("Год выпуска", min_value=1980, max_value=2025, value=2016)
            km_driven = st.number_input("Пробег (км)", min_value=0, max_value=2_500_000, value=50_000, step=1_000)
            mileage = st.number_input("Расход (kmpl)", min_value=0.0, max_value=50.0, value=19.5, step=0.5)
            engine = st.number_input("Объём двигателя (CC)", min_value=500, max_value=5000, value=1248, step=50)
            max_power = st.number_input("Мощность (bhp)", min_value=20.0, max_value=500.0, value=85.0, step=1.0)
        with right:
            fuel = st.selectbox("Топливо", ["Diesel", "Petrol", "CNG", "LPG"])
            seller_type = st.selectbox("Продавец", ["Individual", "Dealer", "Trustmark Dealer"])
            transmission = st.selectbox("Коробка передач", ["Manual", "Automatic"])
            owner = st.selectbox(
                "Владелец",
                ["First Owner", "Second Owner", "Third Owner", "Fourth & Above Owner", "Test Drive Car"],
            )
            seats = st.selectbox("Количество мест", [2, 4, 5, 6, 7, 8, 9, 10, 14], index=2)
        submitted = st.form_submit_button("Предсказать")

    if submitted:
        car = pd.DataFrame([{
            "year": year,
            "km_driven": km_driven,
            "fuel": fuel,
            "seller_type": seller_type,
            "transmission": transmission,
            "owner": owner,
            "mileage": mileage,
            "engine": engine,
            "max_power": max_power,
            "seats": seats,
        }])
        price = model.predict(car[features])[0]
        st.metric("Прогноз цены", f"{price:,.0f}")

    st.subheader("Прогноз по CSV-файлу")
    uploaded = st.file_uploader("Загрузите CSV", type="csv")
    if uploaded is None:
        st.info(f"Нужны колонки: {', '.join(features)}")
    else:
        batch = pd.read_csv(uploaded)
        missing = [col for col in features if col not in batch.columns]
        if missing:
            st.error(f"В файле нет колонок: {', '.join(missing)}")
        else:
            batch_in = batch[features].copy()
            for col in ["mileage", "engine", "max_power"]:
                if not pd.api.types.is_numeric_dtype(batch_in[col]):
                    batch_in[col] = pd.to_numeric(batch_in[col].astype(str).str.split().str[0], errors="coerce")

            batch = batch.copy()
            batch["predicted_price"] = np.round(model.predict(batch_in), 0)
            st.dataframe(batch, hide_index=True)
            st.download_button(
                "Скачать прогнозы",
                data=batch.to_csv(index=False).encode("utf-8"),
                file_name="predictions.csv",
                mime="text/csv",
                on_click="ignore",
            )

with tab_weights:
    st.subheader("Веса модели Ridge")
    names = [n.split("__", 1)[-1] for n in model.named_steps["preprocessor"].get_feature_names_out()]
    coefs = model.named_steps["ridge"].coef_

    weights = pd.DataFrame({"feature": names, "coef": coefs}).sort_values("coef")

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(weights["feature"], weights["coef"])
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Стандартизованный вес")
    st.pyplot(fig)
    plt.close(fig)

    st.dataframe(weights.sort_values("coef", key=abs, ascending=False), hide_index=True)
