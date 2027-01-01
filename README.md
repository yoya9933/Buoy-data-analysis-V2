<div align="center">

# 🌊 浮標資料分析與航道風險評估平台 (V2)

**整合 NODASS／CWA 海象 API、LSTM 深度學習時間序列預測與航道風險門檻判讀的 Streamlit 互動式平台**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-LSTM-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

<br/>

![浮標資料分析平台](https://yoya9933.page/assets/projects/buoy.webp)

</div>

> [!NOTE]
> 航行與現場作業請以官方海象預報、航行規範及現場專業判斷為準。

---

## ✨ 核心亮點與評估摘要

本平台以 **Streamlit** 整合海洋浮標觀測資料、**LSTM** 時間序列預測與波高／風速風險門檻判讀。使用者可讀取本機多格式 CSV 或透過 **NODASS / CWA API** 擷取最新海象資料，檢視測站資料品質、訓練或載入快取 LSTM 模型、繪製未來趨勢曲線，並依設定門檻呈現航道風險等級。

| 模組 | 功能亮點 |
| :--- | :--- |
| 📡 **多元資料整合** | 支援本機多站 CSV（自動處理 UTF-8 / Big5 / CP950 編碼與中英文欄位正規化）與 NODASS / CWA API 即時擷取 |
| 🧠 **LSTM 時序預測** | 雙層 LSTM + Dropout + EarlyStopping，可自訂預測頻率、步數、`look_back`、平滑視窗與缺失值補值策略 |
| ⚡ **雜湊模型快取** | 依資料與超參數產生 hash，自動快取模型（`.keras`）、縮放器（`.joblib`）與訓練歷程（`.json`）至 `trained_models/` |
| 📊 **量化評估指標** | 提供 Train / Validation RMSE、Pearson 相關係數、自訂容許誤差 `epsilon-based hit rate` 與 loss 曲線 |
| 🚦 **航道風險分級** | 依 `config.json` 內的 `RISK_THRESHOLDS` 自動將預測波高／風速分級為 **安全 / 警告 / 危險** |

---

## 🚀 快速開始

**系統需求**：Python 3.10+（建議使用虛擬環境）

```bash
# 1. 建立並啟動虛擬環境
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .\.venv\Scripts\Activate.ps1

# 2. 安裝相依套件
python -m pip install -r requirements.txt

# 3. 啟動 Streamlit 應用
streamlit run app.py
```

啟動後於瀏覽器開啟 `http://localhost:8501`。主要預測頁為 `pages/10_🌊_LSTM模型預測(beta).py`。

### API 連線設定與測試（選用）

若需使用 NODASS 或 CWA API 抓取資料，請先複製 `.env.example` 為本機 `.env` 並填入憑證（詳見 [`API_SETUP.md`](API_SETUP.md) 與 [`API_INTEGRATION_GUIDE.md`](API_INTEGRATION_GUIDE.md)），再執行連線冒煙測試：

```bash
python test_api.py
```

---

## 🏗️ 專案結構與程式入口

```text
Buoy-data-analysis-V2/
├── app.py                               # Streamlit 主頁與 session 初始化
├── pages/
│   └── 10_🌊_LSTM模型預測(beta).py        # 主要 LSTM 時間序列預測與風險判讀頁面
├── utils/
│   ├── helpers.py                       # 設定載入、CSV 欄位正規化、資料載入與共用 helper
│   └── radar.py                         # 雷達／視覺化輔助工具
├── fetch.py                             # NODASS / CWA API 擷取與 CSV 整理
├── test_api.py                          # API credential 與連線 smoke test
├── config.json                          # 資料路徑、參數資訊、測站座標與風險門檻
├── API_SETUP.md                         # API 金鑰與環境設定指南
├── API_INTEGRATION_GUIDE.md             # API 整合說明文件
├── requirements.txt                     # Python 相依套件
├── .env.example                         # 環境變數範本
├── dataset/buoy/                        # 本機浮標觀測資料目錄（工作區）
└── trained_models/                      # LSTM model / scaler / history 本機快取
```

---

## 📥 資料載入與 API 整合

### 本機浮標資料載入

系統支援讀取：
- 測站子資料夾搭配多個 CSV 檔案
- `dataset/buoy/` 根目錄中的獨立（standalone）CSV
- 常見中文與英文欄位名稱，以及 UTF-8、Big5、CP950 等多種文字編碼

`utils/helpers.py` 會自動將常見中文欄位正規化至標準英文鍵值：

| 中文欄位 | 正規化鍵值 |
| :--- | :--- |
| `風速` | `Wind_Speed` |
| `示性波高` | `Wave_Height_Significant` |
| `海面溫度` | `Sea_Temperature` |
| `流速` | `Current_Speed` |
| `潮高` | `Tide_Height` |

### NODASS / CWA API 設定

`fetch.py` 支援 `DATA_SOURCE=nodass` 或 `DATA_SOURCE=cwa`，內建 request timeout、retry 與常見錯誤處理。於本機 `.env` 設定：

```env
# 資料來源（nodass 或 cwa）
DATA_SOURCE=nodass

# NODASS 憑證
NAMR_API_KEY=your_namr_api_key_here

# CWA 憑證與測站選項
CWA_AUTHORIZATION=your_cwa_authorization_here
CWA_STATION_IDS=STATION_A,STATION_B
FETCH_INTERVAL_HOURS=2
FETCH_DAYS_RANGE=2
```

> [!IMPORTANT]
> API 金鑰與授權憑證僅存放在本機 `.env` 或部署環境變數中管理，切勿提交至版本控制，並建議定期輪換憑證。

---

## 🧠 LSTM 預測流程與模型設計

目前 LSTM 頁面採用**單變量時間序列**方式：選定單一測站與數值參數後，以歷史觀測序列預測未來走勢。

### 可調參數

- **資料選擇**：測站（Station）、目標參數（Target parameter）、訓練起訖日期
- **預測與前處理**：預測頻率（`hour` / `day` / `week` / `month` / `year`）、預測步數（Horizon）、缺失值策略（`ffill` / `bfill` / 線性插補 / `dropna`）、移動平均平滑（Moving-average smoothing）
- **模型超參數**：`look_back`、LSTM units、Epochs、Batch size、Dropout、Validation split、Early stopping patience、自訂 `epsilon` 命中誤差範圍

### 前處理與模型架構

1. 依日期範圍篩選並以 Pandas `resample().mean()` 重新取樣。
2. 套用缺失值補值策略與選用之移動平均平滑。
3. 以 `MinMaxScaler` 進行數值縮放，並依 `look_back` 建立序列樣本。
4. 以前段資料作為訓練集、後段資料作為驗證集，遠期預測採遞迴方式生成。

```text
Input
  ↓
LSTM (return_sequences=True)
  ↓
Dropout
  ↓
LSTM
  ↓
Dropout
  ↓
Dense(1)
```

- **Loss**：`mean_squared_error`　|　**Optimizer**：`adam`　|　**EarlyStopping**：監控 `val_loss` 並 `restore_best_weights`

### 模型快取機制

系統依資料與模型超參數產生雜湊值，將相同設定的訓練結果快取於 `trained_models/`，重複查詢時直接載入：

```text
trained_models/
├── lstm_model_<hash>.keras
├── lstm_scaler_<hash>.joblib
└── lstm_history_<hash>.json
```

---

## 📈 評估指標與風險門檻

### 頁面評估摘要

- **資料品質**：訓練時間範圍與筆數、缺失率（Missing percentage）、零值／負值統計、IQR 離群值數量
- **模型表現**：Train / Validation RMSE、Pearson correlation、Loss / Validation loss 歷程曲線
- **Epsilon 命中率**：以容許誤差範圍內的預測比例量化精準度：
  ```text
  abs(prediction - actual) <= epsilon
  ```
- **風險分級**：依 `config.json` 中的 `RISK_THRESHOLDS` 將預測值分類為 **安全 / 警告 / 危險**（未設定門檻的參數標示為「未知」）。

---

## 🧪 離線品質檢查與分層回測（R3）

R3 補強純 numpy／pandas 的離線資料品質與極端海況評估能力，無 API 金鑰即可重現：

- **`utils/core.py` 異常偵測**：新增浪高／週期陡度異常（`compute_wave_steepness`、`detect_steepness_anomalies`）、凍結感測器（`detect_frozen_sensor`）、相鄰小時跳變（`detect_spikes`）、缺測連續段與時間缺口（`summarize_missing_runs`、`summarize_time_gaps`）、品質分數（`compute_quality_score`）與整合報告（`build_anomaly_report`）；對空表、全 NaN、單筆與常數序列皆安全。
- **`scripts/backtest_benchmark.py` 分層評估**：在整體 MAE／RMSE／相關係數之外，加入依實際風險分級（安全／警告／危險／未知）與季節（東北季風季 10–3 月 vs 西南季風／颱風季 4–9 月，依預測目標時間）切片的指標，以及各基線模型的極端事件漏報率（FNR）與誤報率（FPR）；JSON 與繁體中文 Markdown 報告保持位元級確定性。

```bash
# 離線品質／異常偵測整合報告
python -c "from utils.core import build_anomaly_report, generate_demo_buoy_data; import json; print(json.dumps(build_anomaly_report(generate_demo_buoy_data(hours=120)), ensure_ascii=False)[:400])"

# 離線分層回測（預設使用確定性示範資料，輸出 JSON + Markdown 至 backtest_output/）
python scripts/backtest_benchmark.py --hours 504 --output backtest_output

# 以真實觀測 CSV 執行相同分層評估
python scripts/backtest_benchmark.py --csv <observations.csv> \
  --targets Wave_Height_Significant,Wind_Speed \
  --horizons 1,3,6,12 \
  --models persistence,moving_average,exp_smoothing,linear_trend \
  --output backtest_output

# 執行全部離線單元與端對端回歸測試
python -m unittest discover -s tests -v
```

---

## 🔬 Walk-Forward 滾動驗證與統計顯著性（R4）

R4 以純 numpy／pandas 補強論文級時序驗證與統計檢定，全程離線可重現：

- **無資料洩漏 Walk-Forward 切分（`utils/core.py::generate_walk_forward_splits`）**：
  - 支援 `expanding`（訓練視窗自索引 0 擴張）與 `rolling`（固定 `train_window`）兩種模式。
  - 明確 `gap`／`embargo` 間隔（別名 `embargo`，兩者並用取較大值），確保 `train_end <= test_start - gap`、訓練／驗證索引不重疊，且訓練結束嚴格早於驗證開始；多步預測時可將 `gap` 設為預測步長以避免訓練標籤與驗證目標重疊。
- **區塊自助法與 Diebold-Mariano 檢定（`utils/stats.py`）**：
  - `block_bootstrap_ci`／`block_bootstrap_metric_ci`：移動區塊自助法（Moving Block Bootstrap）估算 MAE／RMSE 的 95% 信賴區間，固定 `seed` 可位元級重現。
  - `diebold_mariano_test`：比較兩個預測模型損失差異，支援平方誤差（`squared`）與絕對誤差（`absolute`），採 Newey-West（Bartlett 核）HAC 長期變異數；當損失差為常數或全零（例如同一模型互比）時標記 `degenerate` 並回傳 `None` 統計量與 p-value，避免除以零。
  - `newey_west_long_run_variance`：可獨立呼叫的 HAC 長期變異數估計。
- **回測腳本整合（`scripts/backtest_benchmark.py --walk-forward`）**：
  - 新增 `--walk-forward-mode {expanding,rolling}`、`--walk-forward-splits`、`--walk-forward-gap`、`--walk-forward-window`、`--bootstrap-samples`、`--bootstrap-block-length`、`--bootstrap-seed`、`--confidence`。
  - 每個 fold 的實際 embargo 為 `base_gap + horizon_hours`，輸出各 fold 切分區間與誤差、Pooled 誤差、Fold 均值 ± 標準差、95% 區塊自助法 CI，以及相對 Persistence 的 DM 統計量／p-value（JSON 與繁體中文 Markdown 報告均為確定性輸出）。

```bash
# 無資料洩漏 Walk-Forward 回測（504 小時示範資料，輸出 JSON + Markdown）
python scripts/backtest_benchmark.py --hours 504 --walk-forward --output backtest_output

# 使用 rolling 視窗與自訂 bootstrap 種子
python scripts/backtest_benchmark.py --hours 504 --walk-forward \
  --walk-forward-mode rolling --walk-forward-window 120 \
  --bootstrap-samples 1000 --bootstrap-block-length 24 --bootstrap-seed 2026 \
  --output backtest_output

# 執行全部離線單元與端對端回歸測試（含 R4 Walk-Forward／Bootstrap／DM 測試）
python -m unittest discover -s tests -v
```

---

## 🗺️ 模型驗證說明與後續發展方向

目前頁面採前段訓練、後段驗證搭配 `val_loss` EarlyStopping，並以遞迴方式產出多步遠期預測。後續規劃演進項目：

- 嚴格 Train / Validation / Test 時序切分與 `scaler` fit-on-train-only
- 因果式前處理（Causal preprocessing）與 persistence / seasonal-naive 基線比較
- Walk-forward validation 與預測區間（Prediction interval / uncertainty）
- 自動化 `pytest` 與 CI 流程
- 將模型訓練從 Streamlit UI 抽離為獨立離線訓練管線（Offline pipeline）

---

## 📄 授權條款

本專案採用 [MIT License](LICENSE) 授權。
