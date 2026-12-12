"""CSS 統一入口：將論文方法名稱對應至選站與路由後端，執行訓練、validation 或 testing。

simulate cs navigation
"""

import os, sys
import argparse
import hashlib
import random
import numpy as np
import torch
import matplotlib.pyplot as plt

import traci
from traci import constants as tc
from pathlib import Path
from sumolib import checkBinary
import time
from sumolib.net import readNet
from css.agents.charging import (
    CompactReplayBuffer,
    ContextualLinUCBAgent,
    DiscreteSACAgent,
    PaperBaselineAgent,
    base_DQN,
    base_eDQN,
)
from css.charging import Env, require_route_model
from css.experiment.config import RUN_DIR, cfg_path, net_path, ROUTE_PLANNING_MODE
from css.experiment.scenarios import require_higher_evaluation_assets, validate_environment_assets
from css.experiment.environments import ENVIRONMENT_NAMES, resolve_environment
from css.experiment.training import DRL_train, evaluation, higher_evaluation, save_training_results
from css.experiment.exploration import EDQN_EXPLORATION_MODES
from css.graph import prepare_static
import json

PROJECT_ROOT = Path(__file__).resolve().parents[1]

def plot_train_process(total_reward, total_random = None, total_shortest = None, labelname = 'Total Reward', savename = 'results.png'):
    """輸出 CSS 訓練獎勵及可選的參考策略曲線。"""
    plt.figure()
    plt.plot(total_reward, label=labelname)
    if total_random:
        plt.plot(total_random, label="Min Waiting Reward")
    if total_shortest:
        plt.plot(total_shortest, label="Shortest Reward")
    plt.title('Reward trace')
    plt.xlabel('Episode')
    plt.ylabel('Reward(min)')
    plt.legend()
    plt.savefig(savename)

def fmt_triplet(x):
    """將三項成本統計格式化為終端輸出文字。"""
    return f"({x[0]:.2f}, {x[1]:.2f}, {x[2]:.2f})"


AGENT_BACKENDS = {
    "linucb": "linucb",
    "sacd": "sacd",
    "edqn": "edqn",
    "gcn-rb": "paper_baseline",
}
AGENT_CHOICES = tuple(AGENT_BACKENDS)
ROUTE_MODE_BACKENDS = {"proposed": "dqngnn", "edqn": "dqn", "dijkstra": "dijkstra"}
ROUTE_MODE_CHOICES = tuple(ROUTE_MODE_BACKENDS)
MODE_CHOICES = ("train", "eval", "both")


def canonical_agent_name(name: str) -> str:
    """驗證 CSS 選站名稱，並將舊指令別名轉成目前公開名稱。"""
    canonical = {"paper_baseline": "gcn-rb", "dqn": "edqn"}.get(name, name)
    # Keep the pre-existing plain-DQN command as a compatibility option.
    if canonical not in AGENT_CHOICES and canonical != "plain_dqn":
        raise argparse.ArgumentTypeError(
            f"Unknown agent: {name}. Choose from {', '.join(AGENT_CHOICES)}")
    return canonical


def canonical_route_mode(name: str) -> str:
    """驗證 CSS 固定 RP 模式，並將 dqngnn／dqn 別名轉成 proposed／edqn。"""
    canonical = {"dqngnn": "proposed", "dqn": "edqn"}.get(name, name)
    if canonical not in ROUTE_MODE_CHOICES:
        raise argparse.ArgumentTypeError(
            f"Unknown route mode: {name}. Choose from {', '.join(ROUTE_MODE_CHOICES)}")
    return canonical


def default_route_mode_for_agent(agent_name: str) -> str:
    """依 CSS 方法回傳論文配對的 proposed、edqn 或 dijkstra 路由名稱。"""
    return {"linucb": "proposed", "sacd": "proposed", "edqn": "edqn",
            "gcn-rb": "dijkstra", "plain_dqn": "edqn"}[canonical_agent_name(agent_name)]


def positive_int(value):
    """解析必須大於零的命令列整數，非法值直接交由 argparse 回報。"""
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def parse_args(argv=None) -> argparse.Namespace:
    """解析此入口支援的命令列參數；此步驟不啟動模擬或更新模型。"""
    parser = argparse.ArgumentParser(description="Train or evaluate CS-selection agents.")
    parser.add_argument("--env", choices=ENVIRONMENT_NAMES, default="env", help="Select the road network and its data splits.")
    parser.add_argument("--chargers-per-station", type=positive_int, default=3,
                        help="Parallel chargers at every CS; default: 3. Per-charger charging speed is unchanged.")
    parser.add_argument("--eval-split", choices=("testing", "validation"), default="testing",
                        help="Dataset for final evaluation. Validation requires --mode eval.")
    parser.add_argument("--evaluation-output-dir", type=Path, default=None,
                        help="Optional directory for final evaluation JSON.")
    parser.add_argument("--check-data", action="store_true", help="Validate selected input assets and exit without SUMO or training.")
    parser.add_argument("--agent", type=canonical_agent_name, metavar="{" + ",".join(AGENT_CHOICES) + "}",
                        default="sacd", help="CS-selection method; historical aliases remain accepted.")
    parser.add_argument("--mode", choices=MODE_CHOICES, default="train", help="Run training, evaluation, or both.")
    parser.add_argument("--episodes", type=int, default=1000, help="Number of training episodes.")
    parser.add_argument("--training-start-episode", type=int, default=None, help="Learning start (default: 0 for LinUCB, 250 otherwise).")
    parser.add_argument("--route-mode", type=canonical_route_mode, metavar="{" + ",".join(ROUTE_MODE_CHOICES) + "}",
                        default=None, help="RP method. Defaults: linucb/sacd=proposed, edqn=edqn, gcn-rb=dijkstra.")
    parser.add_argument(
        "--route-checkpoint",
        type=Path,
        default=None,
        help=(
            "Optional checkpoint for the selected route-planning backend. "
            "This is separate from --checkpoint, which belongs to the charging-station agent."
        ),
    )
    parser.add_argument("--replay-buffer-size", type=int, default=100000, help="Replay buffer size for SACD.")
    parser.add_argument('--linucb-alpha', type=float, default=1.0, help='LinUCB exploration strength.')
    parser.add_argument('--linucb-ridge', type=float, default=1.0, help='LinUCB ridge regularization.')
    parser.add_argument('--linucb-linear-only', action='store_true', help='Disable squared LinUCB features.')
    parser.add_argument('--edqn-exploration', choices=EDQN_EXPLORATION_MODES, default='learning_episode',
                        help='eDQN/dqn alias only: uniform warmup then episode epsilon decay, or historical per-EV decay.')
    parser.add_argument('--edqn-epsilon-decay-end-episode', type=int, default=None,
                        help='eDQN one-based decay end (default: 80%% of training episodes); shifts if first update is delayed.')
    parser.add_argument("--no-train-evaluation", action="store_true", help="Disable evaluation during training.")
    parser.add_argument(
        "--no-eval-references",
        action="store_true",
        help="Skip min-waiting and nearest-station reference rollouts in final testing (eval/both); training validation is unchanged.",
    )
    evaluation_group = parser.add_mutually_exclusive_group()
    evaluation_group.add_argument(
        "--higher-evaluation",
        action="store_true",
        help="Use the optional higher-evaluation dataset (must be installed).",
    )
    evaluation_group.add_argument(
        "--standard-evaluation",
        action="store_true",
        help="Use the standard testing dataset (the default).",
    )
    parser.add_argument("--use-gui", action="store_true", help="Use sumo-gui instead of sumo.")
    parser.add_argument('--sumo-trace', action='store_true', help='Record replayable TraCI commands for SUMO crash diagnosis.')
    parser.add_argument('--show-sumo-warnings', action='store_true', help='Show non-fatal SUMO warnings (hidden by default).')
    parser.add_argument('--seed', type=int, default=42, help='Seed Python, NumPy, PyTorch, and LinUCB.')
    parser.add_argument('--checkpoint', type=str, default=None, help='Checkpoint path to save during training and load during evaluation.')
    return parser.parse_args(argv)


def main(argv=None):
    """串接參數檢查、環境與模型載入，以及此入口對應的執行流程。"""
    args = parse_args(argv)
    agent_name = args.agent
    args.agent = AGENT_BACKENDS.get(agent_name, agent_name)
    if args.eval_split == "validation" and (args.mode != "eval" or args.higher_evaluation):
        raise ValueError("--eval-split validation requires --mode eval and standard evaluation")
    # 先固定資料分割與充電站順序；後續所有模型都使用同一環境。
    environment = resolve_environment(args.env)
    if args.higher_evaluation:
        require_higher_evaluation_assets(environment.root)
    # 在啟動 SUMO 前核對路線、goal、SOC 與資料筆數。
    data_summary = validate_environment_assets(environment)
    if args.check_data:
        print(json.dumps(data_summary, ensure_ascii=False, indent=2))
        return 0
    cfg_path, net_path = str(environment.cfg_path), str(environment.net_path)
    RUN_DIR = environment.root
    # 公開方法名稱只在這裡轉成內部後端；保留既有 checkpoint 檔名與模型結構。
    requested_route_name = args.route_mode or default_route_mode_for_agent(agent_name)
    requested_route_mode = ROUTE_MODE_BACKENDS[requested_route_name]
    route_checkpoint = args.route_checkpoint
    if route_checkpoint is None:
        route_checkpoint = require_route_model(requested_route_mode, environment.name)
    else:
        if requested_route_mode == "dijkstra":
            raise ValueError("--route-checkpoint cannot be used with --route-mode dijkstra.")
        route_checkpoint = route_checkpoint.expanduser().resolve()
        if not route_checkpoint.is_file():
            raise FileNotFoundError(f"Route-planning checkpoint not found: {route_checkpoint}")
    if environment.catalog_based and args.checkpoint is None:
        args.checkpoint = str(environment.model_dir / f"{args.agent}_route_{requested_route_mode}.pt")
    if args.mode == "eval" and args.checkpoint is not None and not Path(args.checkpoint).is_file():
        raise FileNotFoundError(f"Charging-selection checkpoint not found: {args.checkpoint}")
    if args.checkpoint is not None and args.mode in {"train", "both"}:
        Path(args.checkpoint).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)
    # 固定 Python、NumPy 與 PyTorch 隨機來源，讓場景與策略可重現。
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    #     sys.exit("Please declare environment variable 'SUMO_HOME'")


    # ### testing small env

    sumoBinary = checkBinary("sumo-gui" if args.use_gui else "sumo")

    stamp = time.strftime("%Y%m%d-%H%M%S")
    log_dir = environment.log_dir / f'run_{stamp}'
    log_dir.mkdir(parents=True, exist_ok=True)
    error_log = log_dir / 'sumo_error.log'
    stdout_log = log_dir / 'sumo_stdout.log'
    trace_log = log_dir / 'traci_trace.py'

    # Keep SUMO diagnostics instead of discarding stdout. A TraCI trace records
    # state-changing commands and can be replayed even when SUMO exits natively.
    cmd = [
        sumoBinary,
        '-c',
        cfg_path,
        '--step-length',
        '0.5',
        '--error-log',
        str(error_log),
    ]
    if not args.show_sumo_warnings:
        cmd.append('--no-warnings')
    sumo_stdout_handle = stdout_log.open('w', encoding='utf-8')
    try:
        start_kwargs = {'stdout': sumo_stdout_handle}
        if args.sumo_trace:
            start_kwargs.update({'traceFile': str(trace_log), 'traceGetters': False})
        traci.start(cmd, **start_kwargs)
        print(f'[sumo] error log: {error_log}')
        print(f'[sumo] stdout log: {stdout_log}')
        if args.sumo_trace:
            print(f'[sumo] TraCI trace: {trace_log}')

        net = readNet(net_path, withInternal=True)

        # 每次執行建立一次靜態圖；新舊路網的號誌對齊規則由環境設定決定。
        static_pack = prepare_static(net, prefer_controlled_tls=environment.prefer_controlled_tls)


        using_gnn = True

        cs_loc = list(environment.stations)
        # 建立充電站佇列並載入固定 RP 權重；此處不是重新訓練 RP。
        env = Env(cs_loc, static_pack, net, environment_name=environment.name,
                  route_mode=requested_route_mode, route_checkpoint=route_checkpoint,
                  chargers_per_station=args.chargers_per_station)
        save_floder = str(RUN_DIR / "training_data_power")

        # def init_power():
        #                     json.dump(save_data, wf, ensure_ascii=False, indent=4)

        # init_power()
        # sys.exit()

        if environment.catalog_based:
            state_dim, action_dim = env.state_dim, env.action_dim
            tensorboard_dir = str(PROJECT_ROOT / 'runs' / environment.name / f'{args.agent}_route_{requested_route_mode}' / stamp)
            if args.agent == 'linucb':
                bandit_agent = ContextualLinUCBAgent(env, alpha=args.linucb_alpha, ridge=args.linucb_ridge,
                                                   replay_capacity=args.replay_buffer_size,
                                                   quadratic_features=not args.linucb_linear_only,
                                                   seed=args.seed, log_dir=tensorboard_dir)
            elif args.agent == 'sacd':
                agent = DiscreteSACAgent(state_dim, action_dim, log_dir=tensorboard_dir)
                replay_buffer = CompactReplayBuffer(args.replay_buffer_size)
            elif args.agent == 'paper_baseline':
                paper_agent = PaperBaselineAgent(env, log_dir=tensorboard_dir)
            elif args.agent == 'plain_dqn':
                agent_dql = base_DQN(state_dim, action_dim, log_dir=tensorboard_dir)
            else:
                agent_edqn = base_eDQN(state_dim, action_dim)
                from torch.utils.tensorboard import SummaryWriter
                agent_edqn.writer = SummaryWriter(log_dir=tensorboard_dir)
        else:
            state_dim = env.state_dim
            action_dim = env.action_dim
            agent = DiscreteSACAgent(state_dim, action_dim)
            REPLAY_BUFFER_SIZE = args.replay_buffer_size
            replay_buffer = CompactReplayBuffer(REPLAY_BUFFER_SIZE)
            bandit_agent = ContextualLinUCBAgent(
                env,
                alpha=args.linucb_alpha,
                ridge=args.linucb_ridge,
                replay_capacity=REPLAY_BUFFER_SIZE,
                quadratic_features=not args.linucb_linear_only,
                seed=args.seed,
            )

            agent_dql = base_DQN(state_dim, action_dim)
            agent_edqn = base_eDQN(state_dim, action_dim)
            paper_agent = PaperBaselineAgent(env)
        USE_AGENT = args.agent
        TRAIN_START_EPISODE = args.training_start_episode
        if TRAIN_START_EPISODE is None:
            TRAIN_START_EPISODE = 0 if USE_AGENT == 'linucb' else 250
        TRAIN_EPISODES = args.episodes
        RUN_EVALUATION = not args.no_train_evaluation
        RUN_HIGHER_EVALUATION = args.higher_evaluation
        RUN_EVAL_REFERENCES = not args.no_eval_references

        ACTIVE_ROUTE_MODE = requested_route_mode
        print(
            f"[config] env={environment.name} data={environment.root} stations={cs_loc} mode={args.mode} agent={agent_name} route_mode={requested_route_name} "
            f"episodes={TRAIN_EPISODES} training_start={TRAIN_START_EPISODE} "
            f"train_eval={RUN_EVALUATION} higher_eval={RUN_HIGHER_EVALUATION} eval_references={RUN_EVAL_REFERENCES} use_gui={args.use_gui} "
            f"route_checkpoint={route_checkpoint} charging_checkpoint={args.checkpoint}"
        )

        if USE_AGENT == 'linucb':
            active_agent = bandit_agent
            active_buffer = bandit_agent.memory
        elif USE_AGENT == "paper_baseline":
            active_agent = paper_agent
            active_buffer = paper_agent.memory
        elif USE_AGENT in {"dqn", "edqn"}:
            active_agent = agent_edqn
            active_buffer = agent_edqn.memory
        elif USE_AGENT == "plain_dqn":
            active_agent = agent_dql
            active_buffer = agent_dql.memory
        elif USE_AGENT == "sacd":
            active_agent = agent
            active_buffer = replay_buffer
        else:
            raise ValueError(f"Unknown USE_AGENT: {USE_AGENT}")


        # 訓練只使用 training 場景，內建選模評估使用 validation。
        if args.mode in {"train", "both"}:
            results = DRL_train(
                env,
                active_agent,
                active_buffer,
                episodes=TRAIN_EPISODES,
                training_start_episode=TRAIN_START_EPISODE,
                run_evaluation=RUN_EVALUATION,
                using_min_waiting=True,
                route_planning_mode=ACTIVE_ROUTE_MODE,
                show_sumo_warnings=args.show_sumo_warnings,
                checkpoint_filename=args.checkpoint,
                environment=environment,
                schedule_seed=args.seed,
                edqn_exploration=args.edqn_exploration,
                edqn_epsilon_decay_end_episode=args.edqn_epsilon_decay_end_episode,
            )

            total_reward, total_eval_rewards, min_waiting_eval_rewards, shortest_eval_rewards, best_data, base_data_1, base_data_2 = results
            print("best eval ", best_data)
            print("min waiting ", base_data_1)
            print("shortest ", base_data_2)

            if args.mode == "train":
                print("end of training")
                return 0

        # plot_train_process(total_reward, savename = "total_rewards")
        # plot_train_process(total_eval_rewards, min_waiting_eval_rewards,shortest_eval_rewards, savename = "total eval rewards")

        print(f"{args.eval_split} ========================================")
        # 最終評估重新載入選定 CSS checkpoint，避免誤用最後一回合的記憶體參數。
        if args.checkpoint is None:
            active_agent.load_para()
        else:
            active_agent.load_para(args.checkpoint)
        # Evaluation must not keep dropout enabled in a loaded station policy.
        for module in vars(active_agent).values():
            if isinstance(module, torch.nn.Module):
                module.eval()
        # eval_cost, rand_cost, shortest_cost, eval_data_bag, rand_data_bag, shortest_data_bag = \
        #     evaluation(env, active_agent, using_min_waiting=True, using_shortest = True, route_planning_mode = ROUTE_PLANNING_MODE[0])

        if RUN_HIGHER_EVALUATION:
            eval_cost, min_waiting_cost, shortest_cost, eval_data_bag, min_waiting_data_bag, shortest_data_bag, detail = \
                higher_evaluation(env, active_agent, using_min_waiting=RUN_EVAL_REFERENCES, using_shortest=RUN_EVAL_REFERENCES, route_planning_mode=ACTIVE_ROUTE_MODE, return_details=True, environment=environment)
            eval_detail_filename = f"higher_evaluation_detail_{USE_AGENT}_{ACTIVE_ROUTE_MODE}_{time.strftime('%Y%m%d-%H%M%S')}.json"
        else:
            eval_cost, min_waiting_cost, shortest_cost, eval_data_bag, min_waiting_data_bag, shortest_data_bag, detail = \
                evaluation(env, active_agent, using_min_waiting=RUN_EVAL_REFERENCES, using_shortest=RUN_EVAL_REFERENCES, route_planning_mode=ACTIVE_ROUTE_MODE, return_details=True, environment=environment, split=args.eval_split)
            eval_detail_filename = f"evaluation_detail_{USE_AGENT}_{ACTIVE_ROUTE_MODE}_{time.strftime('%Y%m%d-%H%M%S')}.json"

        if args.eval_split == "validation":
            eval_detail_filename = eval_detail_filename.replace("evaluation_detail_", "validation_detail_", 1)
        if args.eval_split == "validation" or args.chargers_per_station != 3:
            eval_detail_filename = eval_detail_filename.replace(".json", f"_cs{args.chargers_per_station}.json")
        if args.evaluation_output_dir is not None:
            eval_output_dir = args.evaluation_output_dir.expanduser().resolve()
        elif args.eval_split == "validation":
            eval_output_dir = PROJECT_ROOT / "outputs" / environment.name / f"validation_cs{args.chargers_per_station}"
        else:
            eval_output_dir = environment.output_dir
        eval_output_dir.mkdir(parents=True, exist_ok=True)
        eval_detail_path = eval_output_dir / eval_detail_filename
        detail["evaluation_options"] = {
            "using_min_waiting": RUN_EVAL_REFERENCES,
            "using_shortest": RUN_EVAL_REFERENCES,
        }
        detail["charging_infrastructure"] = {
            "chargers_per_station": args.chargers_per_station,
            "station_count": len(cs_loc),
            "total_chargers": len(cs_loc) * args.chargers_per_station,
            "per_charger_rate_changed": False,
        }
        if "evaluation_scope" in detail:
            detail["evaluation_scope"]["chargers_per_station"] = args.chargers_per_station
        checkpoint = Path(args.checkpoint).resolve() if args.checkpoint is not None else None
        # 同時記錄公開方法名稱與實際模型／RP checkpoint，供交接後追溯。
        provenance = {
            "agent_requested": agent_name,
            "route_mode_requested": requested_route_name,
            "checkpoint": str(checkpoint) if checkpoint is not None else None,
            "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest() if checkpoint is not None else None,
            "seed": args.seed,
            "pytorch_eval_mode": True,
            "chargers_per_station": args.chargers_per_station,
            "route_mode": ACTIVE_ROUTE_MODE,
            "route_checkpoint": str(route_checkpoint) if route_checkpoint is not None else None,
            "route_checkpoint_sha256": hashlib.sha256(Path(route_checkpoint).read_bytes()).hexdigest() if route_checkpoint is not None else None,
        }
        detail["evaluation_provenance"] = provenance
        if args.eval_split == "validation":
            detail["validation_provenance"] = provenance.copy()
        save_training_results(detail, eval_detail_path)

        print(f"agent {fmt_triplet(eval_data_bag)}")
        if RUN_EVAL_REFERENCES:
            print(f"min waiting {fmt_triplet(min_waiting_data_bag)}")
            print(f"shortest {fmt_triplet(shortest_data_bag)}")
        else:
            print("reference strategies skipped (min waiting / nearest station)")
        print(f"detail saved to {eval_detail_path}")

        # eval_cost, rand_cost, shortest_cost, eval_data_bag, rand_data_bag, shortest_data_bag = \
        #     evaluation(env, agent_dql, using_random = True, using_shortest = True, route_planning_mode = ROUTE_PLANNING_MODE[2])


        return 0
    finally:
        try:
            traci.close()
        except Exception:
            pass
        sumo_stdout_handle.close()


if __name__ == "__main__":
    raise SystemExit(main())
