"""在未提供 CSV 時，從 CSS 分割資料夾掃描背景／EV 路線及實際 EV 數。

Discover fixed scenario partitions when an optional manifest is absent.
"""
from __future__ import annotations

from pathlib import Path
import re
import xml.etree.ElementTree as ET

SPLITS = ('training', 'validation', 'testing')


def discover_scenario_rows(root: Path) -> tuple[dict[str, str], ...]:
    """從背景與 EV 檔名建立 CSS 場景列，檢查 p01／p02 配對、實際 EV 數與 seed 分割。"""
    root = Path(root).resolve()
    rows = []
    seed_splits = {}
    for split in SPLITS:
        directory = root / f'{split}_data'
        if not directory.is_dir():
            continue
        backgrounds = {}
        ev_routes = {}
        for path in sorted(directory.glob('*.rou.xml')):
            background = re.fullmatch(r'output_(\d+)_(\d+)\.rou\.xml', path.name)
            ev = re.fullmatch(r'ev_(\d+)_p0([12])_(\d+)\.rou\.xml', path.name)
            if background:
                flow, seed = map(int, background.groups())
                key = (flow, seed)
                if key in backgrounds:
                    raise ValueError(f'Duplicate background scenario: {path}')
                backgrounds[key] = path
            elif ev:
                flow, probability, seed = map(int, ev.groups())
                key = (flow, seed)
                variants = ev_routes.setdefault(key, {})
                if probability in variants:
                    raise ValueError(f'Duplicate EV scenario: {path}')
                variants[probability] = path
            else:
                raise ValueError(f'Unrecognized scenario filename: {path}')
        if not ev_routes:
            raise ValueError(f'No EV scenarios found in {directory}')
        for key in backgrounds.keys() | ev_routes.keys():
            if key not in backgrounds:
                raise FileNotFoundError(f'Missing background route in {split}: {key}')
            if set(ev_routes.get(key, {})) != {1, 2}:
                raise ValueError(f'Each background scenario must include both p01 and p02: {split}, {key}')
        for (flow, seed), variants in sorted(ev_routes.items()):
            if seed in seed_splits and seed_splits[seed] != split:
                raise ValueError(f'Generator seed occurs in multiple dataset splits: {seed}')
            seed_splits[seed] = split
            for probability, path in sorted(variants.items()):
                ids = [v.get('id', '') for v in ET.parse(path).getroot().findall('vehicle')
                       if v.get('id', '').startswith('EV')]
                if not ids or len(ids) != len(set(ids)):
                    raise ValueError(f'EV IDs must be present and unique: {path}')
                rows.append({
                    'split': split,
                    'flow_veh_h': str(flow),
                    'background_seed': str(seed),
                    'penetration': f'p0{probability}',
                    'general_route_file': backgrounds[(flow, seed)].relative_to(root).as_posix(),
                    'ev_route_file': path.relative_to(root).as_posix(),
                    'ev_vehicle_count': str(len(ids)),
                })
    if not rows:
        raise ValueError(f'No scenario partitions found in {root}')
    return tuple(rows)
