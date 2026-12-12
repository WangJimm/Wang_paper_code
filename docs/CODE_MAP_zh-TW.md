# 逐檔程式地圖
此表以目前交接目錄的 Python 原始碼為準。函式用途與副作用記在各函式 docstring；主要入口與回合流程另有行內註解。
模型演算法的訓練器和 CSS 固定推論器分屬不同專案，不能因檔名相近而直接互換。

## Route_Planning
| 檔案 | 用途 | 函式數 |
|---|---|---:|
| [DQN/__init__.py](../Route_Planning/DQN/__init__.py) | DQN 套件公開介面：集中匯出本層功能，供上層模組使用。 | 0 |
| [DQN/dqn_re.py](../Route_Planning/DQN/dqn_re.py) | 非圖 DQN 訓練器與檢查點載入；由共用觀測 adapter 提供論文 eDQN 的觀測介面。 | 15 |
| [DQN/dqngnn_action_re.py](../Route_Planning/DQN/dqngnn_action_re.py) | 逐候選道路評分的 GINE-DQN，供 proposed 與 no-edge-features 消融共用。 | 18 |
| [DQN/dqngnn_re.py](../Route_Planning/DQN/dqngnn_re.py) | 使用固定最大鄰居輸出頭的 GINE-DQN，供 fixed-action-head 消融使用。 | 32 |
| [DQN/ppo_common.py](../Route_Planning/DQN/ppo_common.py) | PPO 的單車軌跡回放、終止／截斷標記及 GAE 計算。 | 15 |
| [DQN/ppo_torch.py](../Route_Planning/DQN/ppo_torch.py) | 以 PyTorch 實作遮罩策略、PPO clipped 更新與 value loss，不依賴 Ray。 | 17 |
| [DQN/sacd.py](../Route_Planning/DQN/sacd.py) | 離散 SAC 的 actor、雙 critic、熵係數與回放更新。 | 36 |
| [DQN/shared_tls_time.py](../Route_Planning/DQN/shared_tls_time.py) | 讓 eDQN、PPO、SAC-Discrete 使用共用的目前節點／目標／號誌／時間觀測。 | 8 |
| [rp/__init__.py](../Route_Planning/rp/__init__.py) | rp 套件公開介面：集中匯出本層功能，供上層模組使用。 | 0 |
| [rp/experiment/__init__.py](../Route_Planning/rp/experiment/__init__.py) | rp.experiment 套件公開介面：集中匯出本層功能，供上層模組使用。 | 1 |
| [rp/experiment/config.py](../Route_Planning/rp/experiment/config.py) | RP 方法登錄、環境路徑、模型特徵設定及訓練／驗證排程。 | 15 |
| [rp/experiment/dijkstra_runner.py](../Route_Planning/rp/experiment/dijkstra_runner.py) | 以 SUMO 實際模擬 Dijkstra 參考路由，並使用與 RP 評估相容的成本與場景設定。 | 16 |
| [rp/experiment/episode_runner.py](../Route_Planning/rp/experiment/episode_runner.py) | RP 單回合模擬：推進 SUMO、處理 EV 決策／抵達／失敗，建立轉移並觸發學習。 | 51 |
| [rp/experiment/evaluation_dataset.py](../Route_Planning/rp/experiment/evaluation_dataset.py) | RP 評估資料覆寫與來源紀錄；核對覆寫資料仍使用相同路網及 SUMO 設定。 | 2 |
| [rp/experiment/reproducibility.py](../Route_Planning/rp/experiment/reproducibility.py) | 設定 Python／NumPy／PyTorch 隨機種子，保存 RNG 狀態及實驗來源紀錄。 | 7 |
| [rp/experiment/runtime_state.py](../Route_Planning/rp/experiment/runtime_state.py) | RP 執行狀態：單車欄位、交通量 EMA 與決策紀錄器。 | 9 |
| [rp/experiment/scenario_catalog.py](../Route_Planning/rp/experiment/scenario_catalog.py) | 讀取 manifest 或掃描資料夾，建立 RP 場景目錄並檢查分割與 EV 配對。 | 4 |
| [rp/experiment/scenario_loader.py](../Route_Planning/rp/experiment/scenario_loader.py) | 將 RP 場景鍵轉成背景路線、EV 路線及依 XML 順序對齊的終點映射。 | 6 |
| [rp/experiment/scenario_selection.py](../Route_Planning/rp/experiment/scenario_selection.py) | 依資料分割列舉 RP 場景，並以固定 seed 建立可重現的訓練抽樣順序。 | 6 |
| [rp/experiment/training.py](../Route_Planning/rp/experiment/training.py) | RP epsilon 排程、執行模式與 training／validation／testing 場景解析。 | 7 |
| [rp/graph/__init__.py](../Route_Planning/rp/graph/__init__.py) | rp.graph 套件公開介面：集中匯出本層功能，供上層模組使用。 | 1 |
| [rp/graph/features.py](../Route_Planning/rp/graph/features.py) | 從 SUMO 路網與動態交通量建立 RP 圖觀測、號誌欄位及邊特徵。 | 9 |
| [rp/graph/snapshots.py](../Route_Planning/rp/graph/snapshots.py) | 凍結圖觀測與候選動作資料，避免回放樣本隨後續模擬狀態改變。 | 1 |
| [rp/reporting/__init__.py](../Route_Planning/rp/reporting/__init__.py) | rp.reporting 套件公開介面：集中匯出本層功能，供上層模組使用。 | 0 |
| [rp/reporting/debug.py](../Route_Planning/rp/reporting/debug.py) | RP 路口、車道及連線診斷輸出。 | 2 |
| [rp/reporting/plotting.py](../Route_Planning/rp/reporting/plotting.py) | 非互動式輸出 RP 訓練／評估圖表。 | 1 |
| [rp/routing/__init__.py](../Route_Planning/rp/routing/__init__.py) | rp.routing 套件公開介面：集中匯出本層功能，供上層模組使用。 | 0 |
| [rp/routing/algorithms.py](../Route_Planning/rp/routing/algorithms.py) | 與學習器分離的最短路徑及路徑成本計算。 | 3 |
| [rp/routing/geometry.py](../Route_Planning/rp/routing/geometry.py) | 處理車道、內部連接道路、路徑追蹤與距離幾何。 | 6 |
| [rp/routing/topology.py](../Route_Planning/rp/routing/topology.py) | 辨識可決策節點、外部道路與合法鄰接候選，壓縮不需決策的道路鏈。 | 9 |
| [rp/sumo/__init__.py](../Route_Planning/rp/sumo/__init__.py) | rp.sumo 套件公開介面：集中匯出本層功能，供上層模組使用。 | 0 |
| [rp/sumo/decisions.py](../Route_Planning/rp/sumo/decisions.py) | 判斷 RP 動作可行性與抵達條件，建立局部動作遮罩。 | 2 |
| [rp/sumo/distance.py](../Route_Planning/rp/sumo/distance.py) | 從 TraCI 車道位置與路線取得剩餘距離。 | 3 |
| [rp/sumo/route_files.py](../Route_Planning/rp/sumo/route_files.py) | 讀寫 SUMO 路線 XML，依實際 EV ID 順序取得車輛與數量。 | 6 |
| [rp/sumo/routing.py](../Route_Planning/rp/sumo/routing.py) | 透過 TraCI 取得候選路段並套用完整路線或下一個路口決策。 | 4 |
| [rp/sumo/runtime.py](../Route_Planning/rp/sumo/runtime.py) | 依場景建立 SUMO reload 參數，對齊路線檔、步長與 seed。 | 1 |
| [rp/sumo/traffic_signals.py](../Route_Planning/rp/sumo/traffic_signals.py) | 快取號誌與轉向拓樸，計算候選動作對應的紅綠燈資訊。 | 7 |
| [rp/sumo/vehicle_spawning.py](../Route_Planning/rp/sumo/vehicle_spawning.py) | 整理已出發車輛的初始路線，讓 RL 在指定決策點接手導航。 | 3 |
| [scripts/__init__.py](../Route_Planning/scripts/__init__.py) | scripts 套件公開介面：集中匯出本層功能，供上層模組使用。 | 0 |
| [scripts/evaluate.py](../Route_Planning/scripts/evaluate.py) | RP testing 入口：載入指定模型，使用 testing 場景並輸出逐場景評估 JSON。 | 3 |
| [scripts/run_experiment.py](../Route_Planning/scripts/run_experiment.py) | RP 主入口：解析方法與環境，啟動 SUMO，執行訓練、validation 選模及續訓存取。 | 82 |
| [scripts/validation.py](../Route_Planning/scripts/validation.py) | RP 獨立 validation 入口：載入指定模型並評估 validation 場景，不更新模型。 | 3 |

## Charging_Station_Selection
| 檔案 | 用途 | 函式數 |
|---|---|---:|
| [css/__init__.py](../Charging_Station_Selection/css/__init__.py) | css 套件公開介面：集中匯出本層功能，供上層模組使用。 | 0 |
| [css/agents/__init__.py](../Charging_Station_Selection/css/agents/__init__.py) | css.agents 套件公開介面：集中匯出本層功能，供上層模組使用。 | 0 |
| [css/agents/charging/__init__.py](../Charging_Station_Selection/css/agents/charging/__init__.py) | css.agents.charging 套件公開介面：集中匯出本層功能，供上層模組使用。 | 0 |
| [css/agents/charging/dqn.py](../Charging_Station_Selection/css/agents/charging/dqn.py) | 歷史 plain-DQN CSS 選站器，保留相容性；不是目前四種論文組合的入口名稱。 | 12 |
| [css/agents/charging/edqn.py](../Charging_Station_Selection/css/agents/charging/edqn.py) | HEDQN 的 CSS 選站網路與回放更新；RP 由入口配對至 edqn（內部 dqn）後端。 | 14 |
| [css/agents/charging/linucb.py](../Charging_Station_Selection/css/agents/charging/linucb.py) | Proposed CSS 的 contextual LinUCB：建立情境特徵、UCB 選站與參數更新。 | 16 |
| [css/agents/charging/paper_baseline.py](../Charging_Station_Selection/css/agents/charging/paper_baseline.py) | GCN-RB 的圖編碼、Rainbow 類型選站網路與優先回放更新。 | 18 |
| [css/agents/charging/sacd.py](../Charging_Station_Selection/css/agents/charging/sacd.py) | SAC-Discrete CSS 的策略／雙 critic、熵係數及回放學習。 | 25 |
| [css/agents/charging/segment_tree.py](../Charging_Station_Selection/css/agents/charging/segment_tree.py) | 提供優先回放使用的區間和／最小值樹及滑動平均統計。 | 15 |
| [css/agents/routing/__init__.py](../Charging_Station_Selection/css/agents/routing/__init__.py) | css.agents.routing 套件公開介面：集中匯出本層功能，供上層模組使用。 | 0 |
| [css/agents/routing/bundles.py](../Charging_Station_Selection/css/agents/routing/bundles.py) | 核對固定 RP 權重的 SHA-256、路網身分與節點順序，避免載入不相容模型。 | 1 |
| [css/agents/routing/dqn.py](../Charging_Station_Selection/css/agents/routing/dqn.py) | CSS 內固定使用的非圖 RP 推論器，載入目前節點／目標／號誌／時間權重。 | 16 |
| [css/agents/routing/dqngnn.py](../Charging_Station_Selection/css/agents/routing/dqngnn.py) | CSS 內固定使用的 Proposed RP 推論器，載入可攜式 GINE 權重。 | 18 |
| [css/agents/routing/edqn.py](../Charging_Station_Selection/css/agents/routing/edqn.py) | 歷史 RP eDQN 推論與相容介面；目前公開 --route-mode edqn 實際對應 routing/dqn.py。 | 24 |
| [css/agents/routing/networks.py](../Charging_Station_Selection/css/agents/routing/networks.py) | 固定 RP 推論器使用的圖編碼器、Q 網路與歷史回放結構。 | 12 |
| [css/charging/__init__.py](../Charging_Station_Selection/css/charging/__init__.py) | css.charging 套件公開介面：集中匯出本層功能，供上層模組使用。 | 0 |
| [css/charging/environment.py](../Charging_Station_Selection/css/charging/environment.py) | CSS 環境與充電站佇列：載入固定 RP 模型、建立距離表、計算等待與充電時間。 | 17 |
| [css/debug.py](../Charging_Station_Selection/css/debug.py) | CSS 路口、車道連線及狀態診斷工具。 | 1 |
| [css/experiment/__init__.py](../Charging_Station_Selection/css/experiment/__init__.py) | css.experiment 套件公開介面：集中匯出本層功能，供上層模組使用。 | 0 |
| [css/experiment/config.py](../Charging_Station_Selection/css/experiment/config.py) | CSS 執行常數、單車狀態、EMA 與歷史相容設定；實際資料分割由 environments/scenarios 選取。 | 4 |
| [css/experiment/departures.py](../Charging_Station_Selection/css/experiment/departures.py) | 車輛出發後壓縮初始路線，讓固定 RP 後端接手導航。 | 4 |
| [css/experiment/environments.py](../Charging_Station_Selection/css/experiment/environments.py) | 選取 CSS 新舊環境、充電站順序、樁數以外的環境資源與輸出路徑。 | 9 |
| [css/experiment/exploration.py](../Charging_Station_Selection/css/experiment/exploration.py) | HEDQN 的回合式 epsilon 探索；從首次成功學習後開始遞減。 | 6 |
| [css/experiment/planning.py](../Charging_Station_Selection/css/experiment/planning.py) | 銜接 CSS 選站與 RP 路由，建立選站候選特徵並處理初始／後續導航決策。 | 10 |
| [css/experiment/scenario_catalog.py](../Charging_Station_Selection/css/experiment/scenario_catalog.py) | 在未提供 CSV 時，從 CSS 分割資料夾掃描背景／EV 路線及實際 EV 數。 | 1 |
| [css/experiment/scenarios.py](../Charging_Station_Selection/css/experiment/scenarios.py) | CSS 場景載入、EV／SOC 對齊、goal 檢查、抽樣排程及評估結果序列化。 | 18 |
| [css/experiment/training.py](../Charging_Station_Selection/css/experiment/training.py) | CSS 訓練與評估主迴圈：選站、固定 RP 導航、排隊結算、模型更新與 validation 選模。 | 9 |
| [css/graph/__init__.py](../Charging_Station_Selection/css/graph/__init__.py) | css.graph 套件公開介面：集中匯出本層功能，供上層模組使用。 | 0 |
| [css/graph/features.py](../Charging_Station_Selection/css/graph/features.py) | 建立 CSS／固定 RP 共用的靜態圖、動態邊交通量與訪問歷史欄位。 | 10 |
| [css/legacy/__init__.py](../Charging_Station_Selection/css/legacy/__init__.py) | css.legacy 套件公開介面：集中匯出本層功能，供上層模組使用。 | 0 |
| [css/legacy/dijkstra.py](../Charging_Station_Selection/css/legacy/dijkstra.py) | 歷史程序式 Dijkstra 模擬，保留作相容與對照；目前四方法使用 experiment/training 主流程。 | 5 |
| [css/reporting/__init__.py](../Charging_Station_Selection/css/reporting/__init__.py) | css.reporting 套件公開介面：集中匯出本層功能，供上層模組使用。 | 0 |
| [css/reporting/plots.py](../Charging_Station_Selection/css/reporting/plots.py) | CSS 訓練／評估圖表輸出工具。 | 1 |
| [css/routing/__init__.py](../Charging_Station_Selection/css/routing/__init__.py) | css.routing 套件公開介面：集中匯出本層功能，供上層模組使用。 | 0 |
| [css/routing/algorithms.py](../Charging_Station_Selection/css/routing/algorithms.py) | CSS 使用的最短路徑與路徑成本函式。 | 4 |
| [css/routing/topology.py](../Charging_Station_Selection/css/routing/topology.py) | 辨識外部道路、可決策路口與合法候選拓樸。 | 6 |
| [css/sumo/__init__.py](../Charging_Station_Selection/css/sumo/__init__.py) | css.sumo 套件公開介面：集中匯出本層功能，供上層模組使用。 | 0 |
| [css/sumo/decisions.py](../Charging_Station_Selection/css/sumo/decisions.py) | CSS 導航的可行動作遮罩與抵達判斷。 | 2 |
| [css/sumo/distance.py](../Charging_Station_Selection/css/sumo/distance.py) | 以車道與路線資訊計算 EV 至目標的剩餘距離。 | 13 |
| [css/sumo/route_files.py](../Charging_Station_Selection/css/sumo/route_files.py) | 讀寫 CSS 路線 XML，依實際 EV ID 順序對齊資料。 | 7 |
| [css/sumo/routing.py](../Charging_Station_Selection/css/sumo/routing.py) | 透過 TraCI 尋找通往選定充電站的路線並套用導航決策。 | 6 |
| [css/sumo/spawning.py](../Charging_Station_Selection/css/sumo/spawning.py) | 處理 RL 接手車輛時的初始路線與出發狀態。 | 3 |
| [css/sumo/traffic_signals.py](../Charging_Station_Selection/css/sumo/traffic_signals.py) | 快取 SUMO 號誌與車道轉向對應，計算候選道路的綠燈時間資訊。 | 11 |
| [scripts/__init__.py](../Charging_Station_Selection/scripts/__init__.py) | scripts 套件公開介面：集中匯出本層功能，供上層模組使用。 | 0 |
| [scripts/run_experiment.py](../Charging_Station_Selection/scripts/run_experiment.py) | CSS 統一入口：將論文方法名稱對應至選站與路由後端，執行訓練、validation 或 testing。 | 8 |

## 交接工具與套件清單
| 檔案 | 用途 |
|---|---|
| [tools/check_handover.py](../tools/check_handover.py) | 只讀檢查 Python 語法、函式說明、四個環境資料及 CSS 固定權重。 |
| [RP requirements.txt](../Route_Planning/requirements.txt) | RP 執行套件範圍；PyTorch 硬體版本另依環境快照準備。 |
| [CSS requirements.txt](../Charging_Station_Selection/requirements.txt) | CSS 執行套件範圍；既有 OSM Python 環境可直接使用。 |

## 主要維護位置
- 新增 RP 方法：先改 `RP_VARIANT_SPECS` 與 agent 建構，再檢查訓練、validation、testing 三個入口。
- 調整 CSS 名稱配對：改 CSS 入口的 `AGENT_BACKENDS`、`ROUTE_MODE_BACKENDS` 與預設配對；模型層仍使用內部名稱。
- 調整路網或充電站：修改環境設定與資料，再核對節點順序、模型 shape 與 CSS bundle manifest。
- 調整資料分割：查場景目錄與 loader；不要從 legacy seed 常數推測目前實際資料。CSS 完整資料檢查目前預期 420／90／90。
- 調整成本或獎勵：查 RP `episode_runner.py`、CSS `experiment/training.py` 與 `charging/environment.py`，並同步更新資料／指標說明。
- 調整儲存與選模：查 RP 主入口及 CSS `DRL_train`；不要把 reward 最大化與報告的正值成本欄位混用。
