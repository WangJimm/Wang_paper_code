# PowerShell 執行方式

請先啟用包含相容 PyTorch／CUDA 與套件的 Python 環境，並將 PowerShell 切換至下載或 clone 後的 `Wang_paper_code` 根目錄。以下命令會使用目前啟用的 Python 與目前專案位置。已驗證版本見 `environment_snapshot.json`；requirements 不包含 PyTorch 的硬體輪子選擇。

所有 `python -m scripts...` 命令都要在對應專案資料夾執行。不要在同一個 Python 程序混匯入兩個專案的 `scripts` 套件。

## 共用環境

```powershell
$paperRoot = (Get-Location).Path
$python = (Get-Command python -ErrorAction Stop).Source
$env:PYTHONHASHSEED = "42"
$env:SUMO_HOME = (& $python -B -c "from pathlib import Path; import sumo; print(Path(sumo.__file__).resolve().parent)").Trim()
$env:SUMO_BINARY = Join-Path $env:SUMO_HOME "bin\sumo.exe"
$env:PATH = (Join-Path $env:SUMO_HOME "bin") + ";" + $env:PATH

Set-Location $paperRoot
& $python -B .\tools\check_handover.py
```

後續程式區塊只會在明確貼上時執行。不要在交接檢查時貼入完整訓練命令。

## RP：選擇環境與方法

下列三階段共用同一組變數。切換 `$rpEnv` 與 `$rpVariant` 即可使用兩個環境及六個方法。

```powershell
Set-Location (Join-Path $paperRoot "Route_Planning")
$rpEnv = "env"                 # 舊環境 env；新環境 new_env
$rpVariant = "proposed"        # proposed / eDQN / PPO / SAC-Discrete / gine_no_edge_features / gine_fixed_action_head
$rpPrefix = @{
    "proposed" = "gine_action"
    "eDQN" = "dqn"
    "PPO" = "ppo_torch"
    "SAC-Discrete" = "sacd"
    "gine_no_edge_features" = "gine_action"
    "gine_fixed_action_head" = "gine"
}[$rpVariant]
$rpRunTag = Get-Date -Format "yyyyMMdd_HHmmss"
$rpOutput = "outputs/paper_training/$rpRunTag/$rpEnv/${rpVariant}_seed42"
$rpCommon = @(
    "--training-seed", "42",
    "--deterministic",
    "--max-decisions-per-ev", "80",
    "--max-simulation-steps", "6000"
)
```

Training：

```powershell
& $python -B -m scripts.run_experiment `
    --env $rpEnv --rp_variant $rpVariant @rpCommon `
    --num-episodes 3000 `
    --epsilon-warmup-episodes 225 `
    --epsilon-decay-end-episode 1200 `
    --scenario-schedule-seed 42 `
    --validation-start-episode 2000 `
    --validation-interval 200 `
    --autosave-every 0 --rewards-save-every 0 `
    --output-dir $rpOutput
if ($LASTEXITCODE -ne 0) { throw "RP training failed" }
```

Validation：

```powershell
$rpCheckpoint = "$rpOutput/${rpPrefix}_best_arrival.pt"
if (-not (Test-Path -LiteralPath $rpCheckpoint)) { throw "Checkpoint not found: $rpCheckpoint" }
& $python -B -m scripts.validation `
    --env $rpEnv --rp_variant $rpVariant @rpCommon `
    --checkpoint $rpCheckpoint --output "$rpOutput/validation.json"
if ($LASTEXITCODE -ne 0) { throw "RP validation failed" }
```

Testing：

```powershell
& $python -B -m scripts.evaluate `
    --env $rpEnv --rp_variant $rpVariant @rpCommon `
    --checkpoint $rpCheckpoint --output "$rpOutput/testing.json"
if ($LASTEXITCODE -ne 0) { throw "RP testing failed" }
```

另開 PowerShell 時，重新設定共用變數，並把 `$rpOutput` 直接指定為實際訓練目錄，避免產生新時間標記後找不到舊模型。

`--autosave-every 0` 與 `--rewards-save-every 0` 關閉定期完整狀態與 reward JSON。它們不會停用 validation、每 100 回合既有模型／曲線輸出或完成時紀錄。若要完整續訓，需有可用的 `--resume-state`；單純模型 checkpoint 不能重建完整回放與 RNG。

## CSS：選擇環境與方法

CSS 三階段使用同一份選站 checkpoint；RP 權重由預設可攜式模型目錄載入。

```powershell
Set-Location (Join-Path $paperRoot "Charging_Station_Selection")
$cssEnv = "env"                  # env / new_env
$cssAgent = "linucb"             # linucb / sacd / edqn / gcn-rb
$cssRoute = @{
    "linucb" = "proposed"
    "sacd" = "proposed"
    "edqn" = "edqn"
    "gcn-rb" = "dijkstra"
}[$cssAgent]
$cssChargers = if ($cssEnv -eq "new_env") { 4 } else { 3 }
$cssRunTag = Get-Date -Format "yyyyMMdd_HHmmss"
$cssOutput = "outputs/paper_training/$cssRunTag/$cssEnv/$cssAgent"
$cssCheckpoint = "$cssOutput/selected.pt"
$cssCommon = @(
    "--env", $cssEnv,
    "--agent", $cssAgent,
    "--route-mode", $cssRoute,
    "--seed", "42",
    "--chargers-per-station", "$cssChargers",
    "--checkpoint", $cssCheckpoint
)
```

資料檢查（不啟動 SUMO）：

```powershell
& $python -B -m scripts.run_experiment --env $cssEnv --check-data
if ($LASTEXITCODE -ne 0) { throw "CSS data check failed" }
```

Training：

```powershell
& $python -B -m scripts.run_experiment @cssCommon --mode train --episodes 1000
if ($LASTEXITCODE -ne 0) { throw "CSS training failed" }
```

Validation：

```powershell
if (-not (Test-Path -LiteralPath $cssCheckpoint)) { throw "Checkpoint not found: $cssCheckpoint" }
& $python -B -m scripts.run_experiment @cssCommon `
    --mode eval --eval-split validation `
    --evaluation-output-dir "$cssOutput/validation" --no-eval-references
if ($LASTEXITCODE -ne 0) { throw "CSS validation failed" }
```

Testing：

```powershell
& $python -B -m scripts.run_experiment @cssCommon `
    --mode eval --eval-split testing `
    --evaluation-output-dir "$cssOutput/testing" --no-eval-references
if ($LASTEXITCODE -ne 0) { throw "CSS testing failed" }
```

另開 PowerShell 時，將 `$cssOutput` 指向實際訓練目錄，再重新建立 `$cssCheckpoint` 與 `$cssCommon`。樁數應和訓練保持一致。

CSS 沒有 RP 的 `--autosave-every`／`--rewards-save-every` 參數。它在 validation reward 改善時保存選站模型，訓練結束保存結果 JSON；訓練結果仍位於預設 `outputs` 或 `outputs/new_env`，不受 `--evaluation-output-dir` 影響。

`--no-eval-references` 只略過獨立評估中的 EST／NCS 額外 rollout；訓練內建 validation 維持原設定。

## 結果與常見問題

- **找不到模組 `scripts`**：先切換到對應專案根目錄，再用 `-m` 啟動。
- **缺少 SUMO_HOME**：重新執行共用環境區塊。SUMO_HOME 指套件安裝根目錄，不是專案資料夾。
- **找不到 checkpoint**：確認環境、方法與執行時間目錄；自訂輸出後要提供明確模型路徑。
- **模型維度／路網 hash 不符**：使用錯誤環境或未轉換的 RP 模型，不應略過此檢查。
- **Goal／SOC 筆數錯誤**：依 XML 真實 EV 順序核對資料；不要只根據 EV 編號補值。
- **刪除 manifest 後場景不同**：核對分割資料夾內是否混入額外 `.rou.xml`，或只搬了部分需求／比例。
- **重跑結果與舊論文數字不同**：先核對 remove／補車版本、Moderate seed pool、樁數與所選 checkpoint，再檢查模型參數。

正式大量執行前，先完成只讀檢查，再以獨立輸出目錄做工程短測。短測縮小回合、決策或步數後的成本不能當作論文結果。
