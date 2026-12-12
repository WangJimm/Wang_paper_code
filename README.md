# Wang paper code 交接說明

這份程式包含兩個可獨立執行的研究專案：RP 負責 EV 路徑規劃，CSS 負責選擇充電站，並呼叫固定的 RP 模型導航。先閱讀本頁，再依需要查閱逐檔說明與執行指令。

| 文件 | 用途 |
|---|---|
| [逐檔程式地圖](docs/CODE_MAP_zh-TW.md) | 每份 Python 程式的作用、閱讀順序與相依層次 |
| [執行指令](docs/RUNNING_zh-TW.md) | PowerShell 環境設定及兩個專案的 training／validation／testing |
| [資料與指標](docs/METRICS_AND_DATA_zh-TW.md) | 資料夾、EV／goal／SOC 配對、成本單位及模型版本注意事項 |
| [環境快照](docs/environment_snapshot.json) | 整理時實際使用的 Python、套件與 CUDA 版本 |
| [本次驗證範圍](docs/VERIFICATION_zh-TW.md) | 註解、語法、94 項回歸測試及資料檢查的範圍 |
| [RP 說明](Route_Planning/README.md) | 六種 RP 方法與 checkpoint 對應 |
| [CSS 說明](Charging_Station_Selection/README.md) | 四種 CSS 組合與固定 RP 權重 |

```mermaid
flowchart LR
    RPD[RP 路線與終點] --> RPT[RP 訓練]
    RPT --> RPV[Validation 選模]
    RPV --> RPE[Testing 評估]
    B[CSS 專用固定 RP 權重] --> C[CSS 選站與導航]
    D[CSS 路線、終點與 SOC] --> C
    C --> V[CSS Validation 選模]
    V --> E[CSS Testing 評估]
```

## 建議閱讀順序

1. 先看兩個專案的 `scripts/run_experiment.py`，理解 CLI 名稱如何選擇環境與方法。
2. 接著看 `experiment/config.py`、環境選取及場景載入，確認資料來自哪個分割。
3. 看回合 runner 或 CSS `experiment/training.py`，理解模擬、模型更新與成本結算。
4. 最後閱讀對應 agent 檔案，了解網路、回放與學習公式。

每份模組都有用途說明；函式使用 docstring 說明職責，重要流程另以行內註解交代資料分割、單位及副作用。既有的詳細英文說明保留，避免在文件整理時遺失原有技術資訊。

## 第一次接手先檢查

先啟用已準備的 Python 環境，再於 `Wang_paper_code` 根目錄執行：

```powershell
python -B .\tools\check_handover.py
```

這個檢查只讀取程式、資料及模型清單，不啟動 SUMO、不開始訓練，也不修改權重。它會檢查兩個專案的四個環境、場景配對、程式語法、函式說明覆蓋率，以及 CSS 固定 RP 權重的雜湊。

通過後再依 [執行指令](docs/RUNNING_zh-TW.md) 進行正式實驗。資料檢查通過不代表新訓練一定收斂，也不代表已完成所有 SUMO 場景的動態評估。

## 交接時必須一起提供

- 兩個專案的 Python 程式與本份文件。
- `env`、`new_env` 的資料資料夾，以及路網、SUMO 設定；CSS 還需要充電站位置。
- CSS 使用的四份固定 RP 權重及各自的 `models_manifest.json`。
- 若要重現已完成的測試，還需要當時選定的 RP／CSS checkpoint、完整 CLI 參數、資料版本與評估結果 JSON。

目前最小程式包含訓練、選模及評估功能。論文最終圖表與配對統計分析的獨立處理程式、原始實驗結果，需另行提供，才能完整重現論文數字。

## 維護原則

- 方法名稱、充電站順序、模型輸入 schema 與路網節點順序都是 checkpoint 契約，不能只改名稱或維度後直接載入舊權重。
- 變更資料時同時更新路線、goal、SOC；不要只讓清單筆數相同而改變逐車配對。
- Validation 用來選模；testing 用於選定模型後的比較。
- RP 與 CSS 的功能相近模組分屬訓練與固定推論用途，合併前需要額外的行為與 checkpoint 相容性驗證。
- `css/legacy`、歷史 plain-DQN 與歷史 RP eDQN 類別保留作相容性用途；目前論文的公開組合以專案 README 為準。
