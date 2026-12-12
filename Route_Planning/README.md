# RP：路徑規劃

RP 為單一 EV 選擇下一個可行道路／路口。程式把場景、SUMO 操作、圖特徵、模型及輸出分層，入口為 `scripts`。

| `--rp_variant` | 實作 | 選定模型檔名前綴 |
|---|---|---|
| `proposed` | GINE 編碼與逐候選道路 Q 評分 | `gine_action` |
| `eDQN` | 非圖 DQN，共用節點／目標／號誌／時間觀測 | `dqn` |
| `PPO` | PyTorch PPO，共用觀測與動作遮罩 | `ppo_torch` |
| `SAC-Discrete` | 離散 SAC，共用觀測與動作遮罩 | `sacd` |
| `gine_no_edge_features` | GINE 消融，邊特徵歸零 | `gine_action` |
| `gine_fixed_action_head` | GINE 消融，固定最大鄰居輸出頭 | `gine` |

名稱區分大小寫。`eDQN` 是目前 `dqn_tls_time` 方法的新 CLI 名稱，不是其他歷史實作中名稱相似的 route-eDQN。

## 入口與分層

| 位置 | 職責 |
|---|---|
| `scripts/run_experiment.py` | 訓練、排程、續訓、validation 選模與檔案存取 |
| `scripts/validation.py` | 讀取選定 checkpoint，評估 validation |
| `scripts/evaluate.py` | 讀取選定 checkpoint，評估 testing |
| `rp/experiment/` | 環境、場景、回合狀態、runner、隨機種子及 Dijkstra 對照 |
| `rp/graph/` | 靜態圖、動態特徵及不可變回放快照 |
| `rp/routing/` | 最短路徑、拓樸與幾何 |
| `rp/sumo/` | TraCI、號誌、車輛出發與路線 XML |
| `DQN/` | 六種方法共用或各自使用的訓練器 |
| `rp/reporting/` | 診斷與繪圖 |

## 環境與資料

`--env env` 是 Brooklyn 舊環境，`--env new_env` 是 Berlin 新環境。資料分割由檔案清單或資料夾取得，不假設 seed 是連續整數。

`scenario_manifest.csv` 可省略。每個環境仍需 `osm.sumocfg`、`env_static_tls.net.xml`，以及各分割的路線與 goal 資料。

目前 testing 已補入新車輛：舊環境 90 場景、1,230 EV；新環境 90 場景、1,905 EV。這是補車後版本，不能直接沿用之前 remove4／remove3 的測試數字。

## 模型與輸出

`*_best_arrival.pt` 優先選 validation 抵達率最高者，同抵達率時再比較成本；另有只接受 100% 抵達的選模別名。自訂訓練輸出目錄後，獨立 validation／testing 應明確提供 `--checkpoint`。

`--checkpoint` 與 `--resume-state` 不同：完整續訓狀態還包括回放、RNG 與排程等資訊。停用定期完整狀態儲存後，不會憑空產生可用的完整續訓檔。

詳細命令見 [執行指令](../docs/RUNNING_zh-TW.md)，每份程式用途見 [程式地圖](../docs/CODE_MAP_zh-TW.md)。
