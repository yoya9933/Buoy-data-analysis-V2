# 浮標資料分析與航道風險評估平台

![浮標資料分析平台](https://yoya9933.page/assets/projects/buoy.webp)

以 Streamlit 建立的海洋浮標資料分析與時間序列預測工具。專案可讀取本機浮標觀測 CSV，也包含 NODASS / CWA API 擷取流程；目前主要分析入口聚焦在測站資料載入、資料品質檢查、LSTM 單變量預測、模型快取與依門檻產生的風險判讀。

> 本專案為研究與資料分析用途。模型輸出與風險等級不能取代官方海象預報、航行規範或人工專業判斷。

## 成果與評估摘要

- 延續 **2025 NODASS 海洋大數據競賽特優** 的實作，整理浮標觀測、繪製預測圖表，並依波高與風速門檻提醒航道風險。
- 模型頁面提供 Train / Validation RMSE、Pearson correlation、epsilon-based hit rate（`abs(prediction - actual) <= epsilon`）與 loss history，作為 prototype backtest 指標；嚴格的獨立 test 評估仍在後續優化中（見「目前模型驗證限制」）。

## 快速開始

需求：Python 3.10+（建議虛擬環境）。

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python scripts/make_demo.py     # 合成示範資料；不覆寫檔案
streamlit run app.py
```

開啟 http://localhost:8501 。主要預測頁為 `pages/10_🌊_LSTM模型預測(beta).py`；使用 NODASS / CWA API 前，先複製 `.env.example` 為 `.env` 並填入自己的 credential（勿提交至 Git）。

## 免金鑰試跑與時間序列回測

上方會建立 `dataset/buoy/SyntheticDemo.csv`。首頁可辨識 **SyntheticDemo**，不用連接 NODASS / CWA。這是可重現的**合成**資料，不是測站觀測或海象驗證；已有同名檔案時不會覆寫。

```bash
python scripts/backtest.py dataset/buoy/SyntheticDemo.csv
python -m unittest discover -s tests -v
```

回測並列「沿用最後觀測值（persistence）」和一個小型 LSTM，在同一組未用於訓練的測試目標比較 1、3、6 小時 MAE 與 RMSE。按時間切 80% 訓練／20% 測試，捨棄目標跨界的訓練窗，測試以當時已知觀測作為輸入，且只用訓練窗估計縮放參數。此腳本的 LSTM 不等同於 Streamlit 頁面已快取的模型。合成資料的數字只驗證流程，**不能拿來當真實預測成效**。

也能傳入自己的逐小時 CSV：須有 `time` 欄、ISO 時間戳記、連續且不重複的時間，以及有限數值。可用 `--column` 選擇欄位；只想跑 baseline 時加 `--baseline-only`，不載入 TensorFlow。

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
NAMR_API_KEY=your_api_key_here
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

> API 金鑰必須放在本機 `.env` 或部署環境變數，請勿提交真實 credential 到 Git。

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

若相同設定已存在，頁面會直接讀取 model、scaler 與 training history，而不是重新訓練。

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

因此它不是一般分類問題中的 accuracy。

## 風險門檻

門檻由 `config.json` 的 `RISK_THRESHOLDS` 提供。概念上會將模型預測值分類成：

- 安全
- 警告
- 危險

若某個參數沒有設定 threshold，系統會回傳「未知」。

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

## 目前模型驗證限制

目前 LSTM 頁面適合作為功能原型與研究展示，但尚不能視為嚴格的 production-grade forecasting evaluation。

現有實作仍有幾個需要重構的點：

1. `MinMaxScaler` 目前在完整選取資料上 `fit_transform()` 後才切 training / validation，因此 validation 的資料分布會進入 scaler。
2. 可選 smoothing 使用 centered moving average，可能引入未來時間點資訊。
3. validation split 同時被 EarlyStopping 使用，因此它屬於 model-selection data，不應被稱為最終 test set。
4. 尚未獨立保留完全不參與模型與 hyperparameter selection 的 final test period。
5. 遠期 forecast 採遞迴方式產生，forecast horizon 增加時誤差可能累積。

較嚴謹的下一版應改成：

```text
Chronological split
  → Train
  → Validation
  → Final Test

Scaler.fit(Train only)
  → transform Validation / Test

Model selection on Validation
  → Final one-time evaluation on Test
```

在完成上述重構前，README 與 UI 中的模型指標應解讀為 prototype backtest，而不是外部泛化能力的最終證明。

## 安全與資料注意事項

- `.env`、API keys、authorization tokens 不應加入 Git。
- `dataset/` 與 `trained_models/` 已設計為本機資料 / generated artifacts。
- 若 credential 曾經提交到公開 Git 歷史，僅從目前檔案刪除不足以視為安全；應撤銷舊 credential 並重新發行。

## 後續優化方向

- 嚴格 Train / Validation / Test 時序切分
- scaler fit-on-train-only
- 非 centered smoothing 或 causal preprocessing
- persistence / seasonal-naive baseline
- walk-forward validation
- prediction interval / uncertainty
- 自動化 pytest 與 CI
- 將 model training 從 Streamlit UI 分離成 offline pipeline
