"""HEDQN 的回合式 epsilon 探索；從首次成功學習後開始遞減。

eDQN exploration starts decaying only after a successful learning update.
"""
from dataclasses import dataclass
import math


EDQN_EXPLORATION_MODES = ('learning_episode', 'legacy_per_ev')


@dataclass
class LearningEpisodeEpsilon:
    """Indices are zero-based internally; configured end episode is one-based.

    Epsilon remains constant within an episode. If the first update is delayed
    by replay readiness, the entire decay window shifts by the same delay.
    """
    warmup_episodes: int
    decay_end_episode: int
    initial_epsilon: float = 1.0
    final_epsilon: float = 0.05
    first_update_index: int | None = None
    successful_updates: int = 0

    def __post_init__(self):
        """在 dataclass 建立後檢查設定值與相依條件是否有效。"""
        if self.warmup_episodes < 0:
            raise ValueError('eDQN warmup episodes must be nonnegative.')
        if self.decay_end_episode <= self.warmup_episodes + 1:
            raise ValueError('eDQN epsilon decay end must be after the first learning episode (one-based).')
        if not 0 <= self.final_epsilon <= self.initial_epsilon <= 1:
            raise ValueError('eDQN epsilon must satisfy 0 <= final <= initial <= 1.')

    @classmethod
    def for_training(cls, episodes, warmup_episodes, decay_end_episode=None):
        """由總回合數與暖身設定建立 HEDQN 探索排程。"""
        if decay_end_episode is None:
            decay_end_episode = max(warmup_episodes + 2, math.ceil(episodes * 0.8))
        return cls(warmup_episodes, decay_end_episode)

    @property
    def decay_intervals(self):
        """回傳首次學習後至 epsilon 遞減終點之間的間隔數。"""
        return self.decay_end_episode - 1 - self.warmup_episodes

    def epsilon(self, episode_index):
        """依首次成功更新的回合與遞減區間計算目前 epsilon。"""
        if self.first_update_index is None:
            return self.initial_epsilon
        progress = max(0., min(1., (episode_index-self.first_update_index)/self.decay_intervals))
        if progress >= 1.:
            return self.final_epsilon
        return self.initial_epsilon + progress * (self.final_epsilon-self.initial_epsilon)

    def record_successful_update(self, episode_index):
        """記錄首次成功更新與累積更新數，讓探索遞減對齊實際學習起點。"""
        if episode_index < self.warmup_episodes:
            raise ValueError('Cannot start eDQN epsilon decay during warmup.')
        if self.first_update_index is None:
            self.first_update_index = episode_index
        self.successful_updates += 1

    def metadata(self):
        """將排程或執行設定整理成可寫入實驗結果的追溯資訊。"""
        return {
            'mode': 'learning_episode',
            'version': 1,
            'unit': 'episode after first successful update',
            'initial_epsilon': self.initial_epsilon,
            'final_epsilon': self.final_epsilon,
            'warmup_episodes': self.warmup_episodes,
            'planned_first_learning_episode': self.warmup_episodes + 1,
            'planned_decay_end_episode': self.decay_end_episode,
            'first_successful_update_episode': None if self.first_update_index is None else self.first_update_index+1,
            'effective_decay_end_episode': None if self.first_update_index is None else self.first_update_index+self.decay_intervals+1,
            'successful_updates': self.successful_updates,
            'episode_numbering': 'one-based',
        }
