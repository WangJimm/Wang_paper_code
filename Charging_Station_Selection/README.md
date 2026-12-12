# CSS：充電站選擇

CSS 為需要充電的 EV 選站，再由固定 RP 模型或 Dijkstra 導航，最後結算各站排隊與充電服務狀態。CSS 訓練不會同步重訓固定 RP 權重。

| 論文方法 | CSS 參數 | RP 參數 | 內部模型後端 |
|---|---|---|---|
| Proposed | `--agent linucb` | `--route-mode proposed` | LinUCB + `routing/dqngnn.py` |
| SAC-Discrete | `--agent sacd` | `--route-mode proposed` | SACD + `routing/dqngnn.py` |
| HEDQN | `--agent edqn` | `--route-mode edqn` | eDQN 選站 + `routing/dqn.py` |
| GCN-RB | `--agent gcn-rb` | `--route-mode dijkstra` | GCN-RB 選站 + Dijkstra |

省略 `--route-mode` 時依上表配對。名稱 `edqn` 在 CSS agent 與 RP 參數中指不同角色；目前公開 RP `edqn` 會轉成內部 `dqn` 後端。歷史 `css/agents/routing/edqn.py` 保留相容用途。

## 入口與程式層次

Training、validation、testing 共用 `scripts/run_experiment.py`：

- 訓練：`--mode train`
- 獨立 validation：`--mode eval --eval-split validation`
- Testing：`--mode eval --eval-split testing`

`css/experiment/training.py` 是主要訓練與評估迴圈；`css/charging/environment.py` 管理充電站與固定 RP；`css/experiment/planning.py` 銜接選站和導航。模型分為 `css/agents/charging` 與 `css/agents/routing`。

## 必要資料與固定模型

各環境保留路線、goal、power 九個分割資料夾，以及 `env_static_tls.net.xml`、`osm.sumocfg`、`cs_locations.json`。`scenario_manifest.csv` 可省略；完整生成與來源驗證工具的 metadata 需求另計。

下列兩個目錄各保留 `dqngnn_best_better_ratio.pt`、`dqn_best_better_ratio.pt`、`models_manifest.json`：

```text
route_planning_agent/DQN/env/
route_planning_agent/DQN/new_env/
```

`best_better_ratio` 是沿用的歷史檔名，實際來源與模型身分應查 `models_manifest.json`。這四份模型是 CSS 的可攜式固定推論版本；若要換成重新訓練的 RP 模型，需另做 schema／節點順序／權重轉換驗證。

舊環境目錄若另有 `edqn_best_better_ratio.pt`、`edqn_best_100pct_arrival_lowest_cost.pt`，它們是歷史 RP eDQN 權重，現有四種 CLI 組合不會載入。這些舊檔可能需要原始相容類別才能反序列化；目前公開 `--route-mode edqn` 使用的是可攜式 `dqn_best_better_ratio.pt`。

`--checkpoint` 是 CSS 選站模型，`--route-checkpoint` 才是固定 RP 權重。使用預設固定 RP 時不用另指定 `--route-checkpoint`。

## 選模與成本

訓練內建 validation 的間隔為 `episodes // 10`（至少 1），程式也在迴圈起點評估。只有 validation 回傳 reward 改善時更新指定 CSS checkpoint；該 reward 與論文報告的正值旅行加等待成本不是同一欄位。

論文總成本使用 `travel_waiting_total_minutes`，不含充電時間。充電服務時間仍會影響後續車輛排隊。詳細定義見 [資料與指標](../docs/METRICS_AND_DATA_zh-TW.md)。

樁數需在訓練與評估保持一致：目前舊環境每站 3 樁、新環境每站 4 樁；新環境的 CLI 預設仍是 3，因此執行新環境時要明確指定 4。

詳細命令見 [執行指令](../docs/RUNNING_zh-TW.md)，每份程式用途見 [程式地圖](../docs/CODE_MAP_zh-TW.md)。
