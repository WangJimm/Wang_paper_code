"""選取 CSS 新舊環境、充電站順序、樁數以外的環境資源與輸出路徑。

Immutable per-run environment selection; legacy config globals stay unchanged.
"""
from __future__ import annotations
from dataclasses import dataclass
import json
from pathlib import Path
from css.experiment import config

ENVIRONMENT_NAMES = ('env', 'new_env')

@dataclass(frozen=True)
class EnvironmentConfig:
    name: str
    root: Path
    training_flows: tuple[int, ...]
    validation_flows: tuple[int, ...]
    testing_flows: tuple[int, ...]
    stations: tuple[str, ...]
    manifest_based: bool = False
    directory_based: bool = False

    @property
    def catalog_based(self):
        """判斷目前環境是否由 manifest 或資料夾場景目錄選取資料。"""
        return self.manifest_based or self.directory_based

    @property
    def prefer_controlled_tls(self):
        # This is a network/model convention, independent of dataset splitting.
        """判斷此路網是否使用 SUMO 控制器 ID 對齊號誌特徵。"""
        return self.name == 'new_env'

    @property
    def cfg_path(self):
        """回傳目前環境的 SUMO 設定檔路徑。"""
        return self.root / 'osm.sumocfg'
    @property
    def net_path(self):
        """回傳目前環境的 SUMO 路網檔路徑。"""
        return self.root / 'env_static_tls.net.xml'
    @property
    def output_dir(self):
        """回傳目前環境的實驗結果輸出目錄。"""
        return self.root.parent / 'outputs' if self.name == 'env' else self.root.parent / 'outputs' / self.name
    @property
    def log_dir(self):
        """回傳目前環境的 SUMO／執行紀錄目錄。"""
        return self.root.parent / 'logs' if self.name == 'env' else self.root.parent / 'logs' / self.name
    @property
    def model_dir(self):
        """回傳目前環境的模型參數儲存目錄。"""
        return self.root.parent / 'parameters' / self.name

    def flows(self, split):
        """取得指定資料分割所使用的背景交通需求清單。"""
        if split not in ('training', 'validation', 'testing'):
            raise ValueError(f'Unknown dataset split: {split}')
        return getattr(self, f'{split}_flows')


def resolve_environment(name='env', project_root=None):
    """選取 CSS 環境與資料來源，同時維持已訓練模型使用的充電站動作順序。"""
    if name not in ENVIRONMENT_NAMES:
        raise ValueError(f'Unknown environment: {name}; choose from {ENVIRONMENT_NAMES}')
    project = Path(project_root) if project_root is not None else config.HERE
    root = project / name
    if name == 'env':
        manifest_present = (root / 'scenario_manifest.csv').is_file()
        if manifest_present or any((root / f'{split}_data').is_dir() for split in ('training', 'validation', 'testing')):
            stations = json.loads((root / 'cs_locations.json').read_text(encoding='utf-8'))
            if set(stations) != {'42496394', '42490303', '42474000'} or len(stations) != 3:
                raise ValueError('Old-environment charging stations must match the bundled route models')
            # Preserve the historical action order used by CSS checkpoints.
            return EnvironmentConfig(name, root, (1500, 1800, 2100), (1500, 1800, 2100),
                                     (1500, 1800, 2100), ('42496394', '42490303', '42474000'), manifest_present, not manifest_present)
        return EnvironmentConfig(name, root, tuple(config.training_veh_flows), tuple(config.validation_veh_flows),
                                 tuple(config.testing_veh_flows), ('42496394', '42490303', '42474000'))
    location_file = root / 'cs_locations.json'
    stations = json.loads(location_file.read_text(encoding='utf-8'))
    if not isinstance(stations, list) or not stations or any(not isinstance(s, str) or not s for s in stations) or len(set(stations)) != len(stations):
        raise ValueError(f'Charging station file must contain unique junction IDs: {location_file}')
    return EnvironmentConfig(name, root, (2650, 2800, 2950), (2650, 2800, 2950), (2650, 2800, 2950), tuple(stations), (root / 'scenario_manifest.csv').is_file(), not (root / 'scenario_manifest.csv').is_file())
