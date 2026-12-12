"""只讀檢查交接程式、資料配對與 CSS 固定模型；不啟動 SUMO 或訓練。"""
from __future__ import annotations

import ast
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys


RP_CHECK = r'''
import json
from rp.experiment.config import PROJECT_DIR,RP_VARIANT_CHOICES,build_selected_env_config,validate_environment_inputs
from rp.experiment.training import resolve_training_scenarios,resolve_validation_scenarios,resolve_testing_scenarios
from scripts import run_experiment,validation,evaluate
report={"variants":list(RP_VARIANT_CHOICES),"environments":{}}
for env in ["env","new_env"]:
    config=build_selected_env_config(PROJECT_DIR,env)
    validate_environment_inputs(config)
    splits={}
    for split,resolver in [("training",resolve_training_scenarios),("validation",resolve_validation_scenarios),("testing",resolve_testing_scenarios)]:
        pairs=resolver(config)
        splits[split]={"scenarios":len(pairs),"evs":sum(len(s.ev_ids) for _,s in pairs)}
    for variant in RP_VARIANT_CHOICES:
        for entry in [run_experiment,validation,evaluate]:
            sys.argv=["check","--env",env,"--rp_variant",variant]
            args=entry.parse_args()
            assert args.rp_variant==variant
    report["environments"][env]=splits
print(json.dumps(report,ensure_ascii=False))
'''

CSS_CHECK = r'''
import hashlib,json
from pathlib import Path
from css.experiment.environments import resolve_environment
from css.experiment.scenarios import validate_environment_assets,scenario_keys_for_split,load_sumo
from scripts import run_experiment
methods={"linucb":"proposed","sacd":"proposed","edqn":"edqn","gcn-rb":"dijkstra"}
report={"methods":methods,"environments":{},"fixed_route_models":{}}
for env in ["env","new_env"]:
    selected=resolve_environment(env)
    summary=validate_environment_assets(selected)
    summary["splits"]={}
    for split in ["training","validation","testing"]:
        keys=scenario_keys_for_split(selected,split)
        summary["splits"][split]={"scenarios":len(keys),"evs":sum(len(load_sumo(environment=selected,split=split,scenario_key=k).evs) for k in keys)}
    report["environments"][env]=summary
    folder=Path("route_planning_agent/DQN")/env
    metadata=json.loads((folder/"models_manifest.json").read_text(encoding="utf-8"))
    assert hashlib.sha256(selected.net_path.read_bytes()).hexdigest()==metadata["network_sha256"],"CSS route network hash mismatch"
    entries={m["filename"]:m for m in metadata["models"]}
    for filename in ["dqngnn_best_better_ratio.pt","dqn_best_better_ratio.pt"]:
        path=folder/filename
        actual=hashlib.sha256(path.read_bytes()).hexdigest()
        assert actual==entries[filename]["sha256"],"CSS fixed route model hash mismatch: "+str(path)
        report["fixed_route_models"][str(path)]=actual
    for agent,route in methods.items():
        for mode,split in [("train","testing"),("eval","validation"),("eval","testing")]:
            args=run_experiment.parse_args(["--env",env,"--agent",agent,"--route-mode",route,"--mode",mode,"--eval-split",split])
            assert (args.agent,args.route_mode)==(agent,route)
            assert run_experiment.default_route_mode_for_agent(agent)==route
print(json.dumps(report,ensure_ascii=False))
'''


def source_summary(root: Path) -> dict:
    """檢查來源程式語法與 docstring；略過資料、虛擬環境及執行產物。"""
    files = functions = documented = 0
    missing = []
    for path in sorted(root.rglob("*.py")):
        generated = {"__pycache__", ".git", ".venv", "venv", "outputs", "logs", "runs", "tmp", "env", "new_env", "provenance"}
        if any(part in generated for part in path.relative_to(root).parts):
            continue
        source = path.read_text(encoding="utf-8-sig")
        tree = ast.parse(source, filename=str(path))
        compile(source, str(path), "exec")
        files += 1
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                functions += 1
                if ast.get_docstring(node):
                    documented += 1
                else:
                    missing.append(f"{path.relative_to(root)}:{node.lineno} {node.name}")
    return {"python_files": files, "functions": functions, "documented_functions": documented,
            "missing_function_docs": missing}


def runtime_environment() -> dict[str, str]:
    """為子程序準備 SUMO 位置及可重現的 seed，不變動專案資料。"""
    environment = dict(os.environ)
    environment.update(PYTHONHASHSEED="42", PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8", MPLBACKEND="Agg")
    if "SUMO_HOME" not in environment:
        spec = importlib.util.find_spec("sumo")
        if spec is None or spec.origin is None:
            raise RuntimeError("找不到 sumo 套件，請先準備已驗證的 Python 環境。")
        environment["SUMO_HOME"] = str(Path(spec.origin).resolve().parent)
    candidates = [Path(environment["SUMO_HOME"]) / "bin" / "sumo.exe",
                  Path(environment["SUMO_HOME"]) / "bin" / "sumo",
                  Path(sys.prefix) / "Scripts" / "sumo.exe"]
    binary = next((path for path in candidates if path.is_file()), None)
    if binary is None:
        raise RuntimeError("找不到 SUMO 執行檔，請核對 SUMO_HOME 與 Python 環境。")
    environment["SUMO_BINARY"] = str(binary)
    return environment


def check_component(name: str, folder: Path, program: str, environment: dict[str, str]) -> dict:
    """在獨立 Python 程序檢查單一專案，避免兩個 scripts 套件互相覆蓋。"""
    result = subprocess.run([sys.executable, "-B", "-c", "import sys\n" + program], cwd=folder,
                            env=environment, capture_output=True, text=True, encoding="utf-8", timeout=180)
    if result.returncode:
        raise RuntimeError(f"{name} 檢查失敗：\n{result.stdout}\n{result.stderr}")
    lines = [line for line in result.stdout.splitlines() if line.strip()]
    if not lines:
        raise RuntimeError(f"{name} 未回傳檢查結果。")
    return json.loads(lines[-1])


def main() -> int:
    """依序檢查程式、RP 與 CSS，將完整結果寫到標準輸出。"""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    root = Path(__file__).resolve().parents[1]
    sources = source_summary(root)
    if sources["missing_function_docs"]:
        raise RuntimeError("有函式缺少說明：\n" + "\n".join(sources["missing_function_docs"]))
    environment = runtime_environment()
    report = {"root": str(root), "source": sources,
              "RP": check_component("RP", root / "Route_Planning", RP_CHECK, environment),
              "CSS": check_component("CSS", root / "Charging_Station_Selection", CSS_CHECK, environment),
              "scope": "靜態與資料／模型來源檢查；不執行 SUMO、不更新模型。", "passed": True}
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(str(error), file=sys.stderr)
        raise SystemExit(1)
