import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras import Sequential
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import Dense, Dropout, LSTM

st.set_page_config(page_title="浮標資料分析平台｜Live Demo", page_icon="🌊", layout="wide")

st.title("🌊 浮標資料分析與航道風險平台 · Live Demo")
st.warning("Demo 使用固定亂數種子的合成海象資料，只用來展示產品流程與互動，不是中央氣象署觀測值，也不可用於實際航行決策。")

@st.cache_data
def make_demo_data(days: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(20260824)
    time = pd.date_range("2026-04-01", periods=days * 24, freq="h")
    t = np.arange(len(time))
    wave = 1.35 + 0.55 * np.sin(t / 38) + 0.18 * np.sin(t / 7) + rng.normal(0, 0.12, len(t))
    wind = 6.2 + 2.6 * np.sin(t / 52 + 0.7) + rng.normal(0, 0.9, len(t))
    current = 0.55 + 0.22 * np.sin(t / 24 + 1.2) + rng.normal(0, 0.06, len(t))
    df = pd.DataFrame({
        "time": time,
        "Wave_Height_Significant": np.clip(wave, 0.05, None),
        "Wind_Speed": np.clip(wind, 0.1, None),
        "Current_Speed": np.clip(current, 0.02, None),
    })
    df.loc[rng.choice(len(df), 36, replace=False), "Wave_Height_Significant"] = np.nan
    df.loc[rng.choice(len(df), 24, replace=False), "Wind_Speed"] = np.nan
    spike_idx = rng.choice(len(df), 8, replace=False)
    df.loc[spike_idx, "Wave_Height_Significant"] *= 2.6
    return df

PARAMS = {
    "示性波高": ("Wave_Height_Significant", "m"),
    "風速": ("Wind_Speed", "m/s"),
    "流速": ("Current_Speed", "m/s"),
}

raw = make_demo_data()

with st.sidebar:
    st.header("Demo controls")
    label = st.selectbox("分析參數", list(PARAMS))
    param, unit = PARAMS[label]
    frequency = st.selectbox("時間尺度", ["每小時", "每日"])
    missing = st.selectbox("缺值處理", ["線性插值", "前向填補", "後向填補", "移除缺值"])
    look_back = st.slider("LSTM look_back", 6, 48, 24, 6)
    epochs = st.slider("Epochs", 4, 16, 8, 2)
    st.caption("模型設定刻意保持輕量，方便公開 Demo 快速訓練。")

work = raw[["time", param]].copy().set_index("time")
if frequency == "每日":
    work = work.resample("D").mean()

if missing == "線性插值":
    work[param] = work[param].interpolate(limit_direction="both")
elif missing == "前向填補":
    work[param] = work[param].ffill().bfill()
elif missing == "後向填補":
    work[param] = work[param].bfill().ffill()
else:
    work = work.dropna()

series = work[param].astype(float)
q1, q3 = series.quantile([0.25, 0.75])
iqr = q3 - q1
outliers = ((series < q1 - 1.5 * iqr) | (series > q3 + 1.5 * iqr)).sum()

c1, c2, c3, c4 = st.columns(4)
c1.metric("原始筆數", f"{len(raw):,}")
c2.metric("處理後筆數", f"{len(series):,}")
c3.metric("原始缺值", int(raw[param].isna().sum()))
c4.metric("IQR 離群值", int(outliers))

st.subheader("01 / Data QA & exploration")
fig = go.Figure()
fig.add_trace(go.Scatter(x=series.index, y=series.values, mode="lines", name=label, line={"width": 1.7}))
fig.update_layout(height=360, margin=dict(l=10, r=10, t=20, b=10), yaxis_title=unit, xaxis_title=None)
st.plotly_chart(fig, use_container_width=True)

st.subheader("02 / Risk rules")
if param == "Wave_Height_Significant":
    warning, danger = 2.5, 4.0
    latest = float(series.iloc[-1])
    level = "危險" if latest >= danger else "警告" if latest >= warning else "正常"
    st.info(f"最新 Demo 值：{latest:.2f} {unit}｜warning ≥ {warning}｜danger ≥ {danger}｜目前：**{level}**")
elif param == "Wind_Speed":
    warning, danger = 10.0, 17.0
    latest = float(series.iloc[-1])
    level = "危險" if latest >= danger else "警告" if latest >= warning else "正常"
    st.info(f"最新 Demo 值：{latest:.2f} {unit}｜warning ≥ {warning}｜danger ≥ {danger}｜目前：**{level}**")
else:
    st.info("目前正式 config 沒有為流速設定航行風險門檻，因此 Demo 不自行捏造門檻。")

st.subheader("03 / LSTM validation")
st.write("按下按鈕後會在這台 Demo 主機即時訓練一個小型 LSTM，使用時間序列前段訓練、後段驗證，不做隨機切分。")

if st.button("訓練 LSTM Demo", type="primary"):
    values = series.to_numpy(dtype=np.float32).reshape(-1, 1)
    if len(values) < look_back + 30:
        st.error("資料量不足，請改用每小時尺度或降低 look_back。")
        st.stop()

    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(values)
    X, y = [], []
    for i in range(len(scaled) - look_back):
        X.append(scaled[i:i + look_back])
        y.append(scaled[i + look_back, 0])
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)
    split = max(int(len(X) * 0.8), 1)
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    model = Sequential([
        LSTM(24, return_sequences=True, input_shape=(look_back, 1)),
        Dropout(0.15),
        LSTM(12),
        Dense(1),
    ])
    model.compile(optimizer="adam", loss="mse")
    with st.spinner("Training LSTM…"):
        model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=32,
            verbose=0,
            callbacks=[EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)],
        )

    pred_scaled = model.predict(X_val, verbose=0).reshape(-1, 1)
    pred = scaler.inverse_transform(pred_scaled).ravel()
    actual = scaler.inverse_transform(y_val.reshape(-1, 1)).ravel()
    rmse = float(np.sqrt(mean_squared_error(actual, pred)))
    corr = float(np.corrcoef(actual, pred)[0, 1]) if len(actual) > 1 else np.nan

    m1, m2, m3 = st.columns(3)
    m1.metric("Validation RMSE", f"{rmse:.3f} {unit}")
    m2.metric("Correlation R", "—" if np.isnan(corr) else f"{corr:.3f}")
    m3.metric("Validation samples", f"{len(actual):,}")

    val_index = series.index[-len(actual):]
    result = pd.DataFrame({"time": val_index, "actual": actual, "prediction": pred})
    chart = go.Figure()
    chart.add_trace(go.Scatter(x=result["time"], y=result["actual"], name="Actual"))
    chart.add_trace(go.Scatter(x=result["time"], y=result["prediction"], name="LSTM prediction"))
    chart.update_layout(height=390, margin=dict(l=10, r=10, t=20, b=10), yaxis_title=unit)
    st.plotly_chart(chart, use_container_width=True)
    st.download_button("下載 validation CSV", result.to_csv(index=False).encode("utf-8"), "lstm_demo_validation.csv", "text/csv")
    st.caption("這些 RMSE / R 只描述合成 Demo dataset 上的本次訓練，不代表真實海象資料的模型效能。")

st.divider()
st.caption("Source project: yoya9933/Buoy-data-analysis-V2 · Demo mode intentionally separates synthetic showcase data from real observation datasets.")
