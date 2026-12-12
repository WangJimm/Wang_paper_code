"""讓 eDQN、PPO、SAC-Discrete 使用共用的目前節點／目標／號誌／時間觀測。

Three non-graph baselines with an identical, versioned observation.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .dqn_re import DQNAgentRefactored
from .ppo_torch import TorchPPOAgentRefactored
from .sacd import SACDAgentRefactored


OBSERVATION_SCHEMA = "node_goal_tls_time_v1"


@dataclass(frozen=True)
class NodeGoalTLSTimeShape:
    num_nodes: int
    max_neighbors: int
    time_normalizer_sec: float = 3600.0
    observation_schema: str = OBSERVATION_SCHEMA
    action_feature_dim: int = 0

    @property
    def tls_state_dim(self) -> int:
        """回傳填補至最大鄰居數後的號誌特徵維度。"""
        return self.max_neighbors * 2

    @property
    def state_dim(self) -> int:
        """回傳此觀測 schema 所需的總狀態維度。"""
        return self.num_nodes * 2 + self.tls_state_dim + 1

    @property
    def dqn_input_dim(self) -> int:
        """回傳 DQN 網路需要的完整輸入維度。"""
        return self.state_dim

    @property
    def ppo_input_dim(self) -> int:
        """回傳 PPO 策略／價值網路需要的完整輸入維度。"""
        return self.state_dim


class SharedTLSTimeObservation:
    observation_schema = OBSERVATION_SCHEMA
    requires_graph_data = False
    uses_route_features = False

    def build_shared_observation(self, base_state, tls, current_time_sec):
        """[current one-hot, goal one-hot, K x (red wait, green left), time].

        build_tls_state already expresses each signal duration in minutes.
        Empty candidate slots are zero; SUMO time is divided by 3600 seconds.
        """
        base_state = base_state.to(self.device, dtype=torch.float32).reshape(-1)
        if base_state.numel() != 2 * self.num_nodes:
            raise ValueError("Expected current-node and target-node one-hots")
        if len(tls) > self.a_size:
            raise ValueError("More TLS rows than local candidate slots")
        signals = torch.zeros((self.a_size, 2), device=self.device, dtype=torch.float32)
        if tls:
            values = torch.as_tensor(tls, device=self.device, dtype=torch.float32)
            if values.shape != (len(tls), 2):
                raise ValueError("Each TLS row must contain two values")
            signals[:len(tls)] = values
        time = base_state.new_tensor([float(current_time_sec) / self.shape.time_normalizer_sec])
        observation = torch.cat([base_state, signals.flatten(), time])
        if not torch.isfinite(observation).all():
            raise ValueError("Non-finite shared observation")
        return observation

    def validate_observation_checkpoint(self, checkpoint):
        """拒絕與目前共用觀測 schema 或路網維度不相容的檢查點。"""
        shape = checkpoint.get("shape")
        if getattr(shape, "observation_schema", None) != self.observation_schema:
            raise ValueError("Checkpoint observation schema differs; train a fresh *_tls_time model.")
        if shape != self.shape:
            raise ValueError("Checkpoint network/observation shape differs from the selected environment.")


class TLSTimeDQNAgent(SharedTLSTimeObservation, DQNAgentRefactored):
    pass


class TLSTimePPOAgent(SharedTLSTimeObservation, TorchPPOAgentRefactored):
    def __init__(self, shape, *, device=None):
        # Retain the current PPO-route training settings, but use its plain MLP
        # counterpart: no route features, route scorer, or private action filter.
        """以共用節點／目標／號誌／時間觀測初始化 PPO 訓練器。"""
        super().__init__(shape, lr=3e-4, train_batch_size=1024,
                         sgd_minibatch_size=256, num_sgd_iter=10,
                         entropy_coeff=0.01, initial_kl_coeff=0.0,
                         target_kl=0.02, device=device)


class TLSTimeSACDAgent(SharedTLSTimeObservation, SACDAgentRefactored):
    pass


def build_shared_tls_time_agent(agent_type, static_pack, *, sacd_options=None):
    """以同一觀測 schema 建立 eDQN、PPO 或 SAC-Discrete 訓練器。"""
    shape = NodeGoalTLSTimeShape(len(static_pack["nid2idx"]),
                                max(len(v) for v in static_pack["adj"].values()))
    classes = {"dqn": TLSTimeDQNAgent, "ppo_torch": TLSTimePPOAgent, "sacd": TLSTimeSACDAgent}
    options = (sacd_options or {}) if agent_type == "sacd" else {}
    return classes[agent_type](shape, **options)
