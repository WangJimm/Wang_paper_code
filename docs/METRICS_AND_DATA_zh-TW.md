# 資料契約與成本指標

## 資料分割

兩個專案目前都採每需求 100 個背景 seed，分為 training 70、validation 15、testing 15；每個背景含 1%／2% 兩個 EV 版本。每個環境總共有 420 個 training、90 個 validation、90 個 testing 場景。

舊環境需求為 1500／1800／2100 veh/h，新環境為 2650／2800／2950 veh/h。每個 testing 需求包含 30 場景。

目前檔案的 testing EV 總數是舊環境 1,230、新環境 1,905。RP 曾有 remove4／remove3 版本；現在補入的是新車流與終點，重跑後的結果需使用新資料版本解讀。

CSS 新環境的 Moderate testing 使用 batch05 替換版本，和 RP 目前資料的 Moderate seed pool 不同。兩專案總 EV 數相同，不代表逐場景背景或 OD 相同。需要跨專案配對時，必須先核對需求、seed、EV ID／路線與資料雜湊。

## 檔案配對

以需求 1800、seed 30058、1% 為例：

```text
testing_data/output_1800_30058.rou.xml
testing_data/ev_1800_p01_30058.rou.xml
testing_data_goal/goal_ev_1800_p01_30058.json
testing_data_power/power_ev_1800_p01_30058.json  # CSS 才需要
```

- 背景 `output_*` 與 EV `ev_*` 必須成組存在，p01／p02 配對使用同一需求與 seed。
- Goal 與 SOC 清單按 EV XML 的實際順序配對，不按 `EV_0, EV_1, ...` 的連續編號推測。EV ID 可以不連續，但每個檔案內不能重複。
- CSS 初始 SOC 需符合目前資料契約的 0.20–0.40 範圍，goal 必須位於該環境的充電站清單。
- CSS 的 goal 是資料檢查與來源紀錄的一部分；選站策略仍自行決定目標站。
- 不要把同一 generator seed 放到不同分割。數字相同但需求不同的場景，後續統計分群要另外說明其假設。

## 單位與時間範圍

目前 SUMO 每步為 0.5 秒。RP 常用的 6,000 步上限等於 3,000 秒模擬時間；背景需求通常排程於前 1,800 秒。這些參數與另外做的交通指標探針實驗之 7,200 秒觀測上限是不同設定。

程式內 TraCI 時鐘、抵達時間與 CSS 充電樁可用時間使用秒；報告用成本轉為分鐘。EV 比例是場景版本名稱；場景內總成本會隨 EV 數增加，不能誤稱為每 EV 平均成本。

## RP 指標

- `episode_cost_minutes`／場景總成本：同一場景各 EV 路由階段時間成本加總。
- `penalized_episode_cost_minutes`：對未完成車輛套用失敗成本後的加總，應與 raw cost 分開報告。
- 抵達率分母包含本場景受控 EV。發生 teleport、死路、超出決策／模擬上限等情形，要連同失敗原因解讀。
- `*_best_arrival.pt` 依 validation 抵達率優先、同率再依成本選模；其他 100%-arrival 別名有完整抵達門檻。

## CSS 指標

`evaluation` 的 details JSON 有 `metric_definition`，分析時優先以該欄位解讀。

| 欄位 | 定義 |
|---|---|
| `travel_cost_minutes` | 同場景各 EV 的正值旅行時間加總 |
| `waiting_cost_minutes` | 同場景各 EV 的正值排隊等待時間加總 |
| `travel_waiting_total_minutes` | 上述兩者相加，不含充電服務時間 |
| `route_failure_count` | 未在路由政策下正常完成的 EV 數 |

目前路由失敗以 3,000 秒（50 分鐘）的保守旅行成本結算，不能把未完成車輛當成零成本。訓練與選模使用的負 reward 可能包含充電時間，不能只取負號當成上述旅行加等待成本。

CSS 服務時間模型是由目前 SOC 充至 0.9，每 15 分鐘增加 0.7 SOC。增加充電樁只改變並行服務容量，不改變單樁服務速率。

## 資料與模型版本

每次正式結果應一起保存 CLI、資料版本／雜湊、所選 checkpoint 與逐場景 JSON。不要將 remove 版本、補車版本或 Moderate 不同 seed pool 的結果混成同一份配對比較。

目前資料可直接由資料夾掃描。若另外保留 manifest，程式會優先使用它，因此修改路線或 EV 數後，manifest 也必須同步更新或從執行副本移出。

CSS `provenance` 是來源追溯材料，一般訓練／評估不讀取；完整 `verify_dataset.py` 則仍有 metadata／來源檔案需求。它與本交接的只讀執行檢查器用途不同。
