# 浮標資料分析與航道風險評估平台

![浮標資料分析平台](https://yoya9933.page/assets/projects/buoy.webp)

以 Streamlit 整合浮標觀測、LSTM 預測與波高／風速門檻判讀的分析平台。讀取本機 CSV 或從 NODASS／CWA API 擷取資料，檢查測站品質、繪製預測曲線，並顯示設定門檻對應的風險等級。

> 航行與現場作業以官方海象預報、航行規範及現場判斷為準。

## 成果與評估摘要

- 整理浮標觀測、繪製預測曲線，並依波高與風速門檻呈現風險等級。
- 模型頁面提供 Train / Validation RMSE、Pearson correlation、epsilon-based hit rate（`abs(prediction - actual) <= epsilon`）與 loss history，量化模型在訓練與驗證資料上的擬合與預測表現（見「模型驗證方法」）。

## 快速開始

需求：Python 3.10+（建議虛擬環境）。

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python scripts/make_demo.py     # 選用：建立合成示範資料
streamlit run app.py
```

開啟 http://localhost:8501 。主要預測頁為 `pages/10_🌊_LSTM模型預測(beta).py`；使用 NODASS / CWA API 前，先複製 `.env.example` 為 `.env` 並填入自己的 credential，存放在本機環境。

## 免金鑰試跑與時間序列回測

`scripts/make_demo.py` 建立 `dataset/buoy/SyntheticDemo.csv`。Streamlit 首頁可直接載入 **SyntheticDemo**；以合成逐小時資料重跑流程，保留原有同名檔案。

```bash
python scripts/backtest.py dataset/buoy/SyntheticDemo.csv
python -m unittest discover -s tests -v
```

獨立回測以持續值基線（沿用最後一筆觀測）與小型 LSTM 比較 1、3、6 小時的 MAE 和 RMSE。資料按時間切為前 80% 訓練、後 20% 測試；排除目標跨越切分點的訓練樣本，只用訓練窗擬合縮放參數。測試輸入使用預測當下已知的數值。結果適用於這組合成資料；真實海況表現須另外以測站觀測回測。

自備資料時，提供含 `time` 欄、ISO 時間戳、連續且無重複的逐小時紀錄，以及有限數值。可用 `--column` 指定預測欄位；`--baseline-only` 只跑持續值基線，免載入 TensorFlow。

## 目前主要程式入口

- `app.py`：Streamlit 主頁與 session 初始化。
- `pages/10_🌊_LSTM模型預測(beta).py`：目前主要 LSTM 預測頁面。
- `utils/helpers.py`：設定載入、CSV 欄位正規化、資料載入與共用 helper。
- `fetch.py`：NODASS / CWA API 抓取與 CSV 整理。
- `test_api.py`：API credential / connection smoke test。
- `config.json`：資料路徑、參數資訊、測站座標與風險門檻。
- `dataset/buoy/`：本機浮標資料。
- `trained_models/`：LSTM model / scaler / training history 本機快取。

## 功能

### 浮標資料載入

系統可處理：

- 測站子資料夾 + 多個 CSV。
- `dataset/buoy/` 根目錄中的 standalone CSV。
- 中文與英文常見欄位名稱。
- 多種文字編碼，包括 UTF-8、Big5、CP950 等。

`utils/helpers.py` 會將常見中文欄位正規化到既有英文 key，例如：

- `風速` → `Wind_Speed`
- `示性波高` → `Wave_Height_Significant`
- `海面溫度` → `Sea_Temperature`
- `流速` → `Current_Speed`
- `潮高` → `Tide_Height`

### NODASS / CWA API

`fetch.py` 支援兩種資料來源：

```text
DATA_SOURCE=nodass
```

或：

```text
DATA_SOURCE=cwa
```

NODASS credential 使用：

```text
NAMR_API_KEY=your_namr_api_key_here
```

CWA credential 使用：

```text
CWA_AUTHORIZATION=your_cwa_authorization_here
```

也可設定：

```text
CWA_STATION_IDS=STATION_A,STATION_B
FETCH_INTERVAL_HOURS=2
FETCH_DAYS_RANGE=2
```

API 程式包含 request timeout、retry 與常見錯誤處理。

> API 金鑰存放在本機 `.env` 或部署環境變數中管理。

## LSTM 預測流程

目前 LSTM 頁面採單變量時間序列方式：一次選擇一個測站與一個數值參數，使用歷史觀測值預測未來序列。

### 可調設定

- Station
- Target parameter
- Forecast frequency：hour / day / week / month / year
- Forecast horizon
- Training start / end date
- Missing-value strategy
- Moving-average smoothing
- `look_back`
- LSTM units
- Epochs
- Batch size
- Dropout
- Validation split
- Early stopping patience
- 自訂 epsilon 命中範圍

### 預處理

目前流程會：

1. 依日期範圍篩選資料。
2. 使用 Pandas `resample().mean()` 重新取樣。
3. 依設定進行 `ffill`、`bfill`、linear interpolation 或 dropna。
4. 可選擇 moving-average smoothing。
5. 使用 `MinMaxScaler` 對目標數列做縮放。
6. 依 `look_back` 建立 sequence samples。
7. 以前段資料做 training、後段資料做 validation。

### 模型結構

目前模型為：

```text
Input
  ↓
LSTM(return_sequences=True)
  ↓
Dropout
  ↓
LSTM
  ↓
Dropout
  ↓
Dense(1)
```

Loss：`mean_squared_error`

Optimizer：`adam`

Early stopping：監控 `val_loss` 並 restore best weights。

## 模型快取

系統會依模型與資料設定產生 hash，並將相同設定的模型快取在 `trained_models/`：

```text
lstm_model_<hash>.keras
lstm_scaler_<hash>.joblib
lstm_history_<hash>.json
```

相同設定已存在時，頁面直接讀取 model、scaler 與 training history，快速載入既有模型。

## 評估與結果

頁面目前可顯示：

- 訓練資料時間範圍與筆數
- 資料品質摘要
- Missing percentage
- Zero / negative values
- IQR outlier count
- Train / validation RMSE
- Pearson correlation
- epsilon-based hit rate
- Loss / validation loss history
- Future forecast curve
- Risk classification

epsilon-based hit rate 定義為：

```text
abs(prediction - actual) <= epsilon
```

以容許誤差範圍內的預測比例量化預測精準度。

## 風險門檻

門檻由 `config.json` 的 `RISK_THRESHOLDS` 提供。概念上會將模型預測值分類成：

- 安全
- 警告
- 危險

已設定 threshold 的參數依門檻分類，其餘參數標示為「未知」。

## 啟動

建議建立虛擬環境：

```bash
python -m venv .venv
```

Windows：

```powershell
.\.venv\Scripts\Activate.ps1
```

macOS / Linux：

```bash
source .venv/bin/activate
```

安裝依賴：

```bash
python -m pip install -r requirements.txt
```

啟動：

```bash
streamlit run app.py
```

預設網址：

```text
http://localhost:8501
```

## API connection test

先建立不提交至 Git 的 `.env`，再執行：

```bash
python test_api.py
```

測試程式會檢查目前 `DATA_SOURCE` 所需 credential 與基本 API response。

## 專案結構

```text
.
├── app.py
├── pages/
│   └── 10_🌊_LSTM模型預測(beta).py
├── utils/
│   └── helpers.py
├── dataset/
│   └── buoy/
├── trained_models/          # local generated cache
├── fetch.py
├── test_api.py
├── config.json
├── requirements.txt
└── .env.example
```

## 模型驗證方法

LSTM 頁面用前段資料訓練、後段資料驗證，並以 `val_loss` 監控 EarlyStopping。畫面呈現訓練／驗證集指標；遠期預測以遞迴方式產生。

上方的獨立回測另行訓練小型 LSTM，按時間切分並以持續值基線比較；Streamlit 頁面維持原有模型與快取流程。

## 安全與資料管理

- `.env`、API keys、authorization tokens 存放在本機與部署環境變數中管理。
- `dataset/` 與 `trained_models/` 存放於本機，作為資料與 generated artifacts 的工作區。
- credential 定期輪換，以新 credential 取代舊 credential，維持存取安全。

## 後續發展方向

- 嚴格 Train / Validation / Test 時序切分
- scaler fit-on-train-only
- causal preprocessing（因果式前處理）
- persistence / seasonal-naive baseline
- walk-forward validation
- prediction interval / uncertainty
- 自動化 pytest 與 CI
- 將 model training 從 Streamlit UI 分離成 offline pipeline
