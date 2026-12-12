"""讀取 manifest 或掃描資料夾，建立 RP 場景目錄並檢查分割與 EV 配對。

Read explicit scenario partitions without inferring continuous seed ranges.
"""
from __future__ import annotations
import csv
import json
import re
import xml.etree.ElementTree as ET
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

SPLITS = ("training", "validation", "testing")

@dataclass(frozen=True)
class CatalogScenario:
    split: str
    flow_name: str
    probability_index: int
    seed: int
    general_route_file: Path
    ev_route_file: Path
    goal_file: Path
    ev_count: int


def load_scenario_catalog(manifest: Path) -> tuple[CatalogScenario, ...]:
    """Validate filenames, split membership, paired variants and reused seeds."""
    root = manifest.parent.resolve()
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"split", "flow_veh_h", "background_seed", "penetration",
                    "general_route_file", "ev_route_file", "ev_vehicle_count"}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError(f"Missing scenario manifest columns: {manifest}")
        rows = list(reader)
    records = []
    seen = set()
    seed_splits = defaultdict(set)
    paired = defaultdict(set)
    for row in rows:
        split, flow, penetration = row["split"], row["flow_veh_h"], row["penetration"]
        if split not in SPLITS or penetration not in ("p01", "p02") or not flow.isdigit():
            raise ValueError(f"Invalid scenario manifest row: {row}")
        seed, count = int(row["background_seed"]), int(row["ev_vehicle_count"])
        probability = int(penetration[1:])
        key = (flow, probability, seed)
        if key in seen or count <= 0 or seed < 0:
            raise ValueError(f"Duplicate or invalid scenario: {key}")
        seen.add(key)
        seed_splits[seed].add(split)
        paired[(split, flow, seed)].add(probability)
        general = root / f"{split}_data" / f"output_{flow}_{seed}.rou.xml"
        ev = root / f"{split}_data" / f"ev_{flow}_{penetration}_{seed}.rou.xml"
        for column, expected in (("general_route_file", general), ("ev_route_file", ev)):
            actual = (root / row[column]).resolve()
            if not actual.is_relative_to(root) or actual != expected.resolve():
                raise ValueError(f"Manifest {column} does not match split/filename: {row}")
        goal = root / f"{split}_data_goal" / f"goal_ev_{flow}_{penetration}_{seed}.json"
        records.append(CatalogScenario(split, flow, probability, seed, general, ev, goal, count))
    if {record.split for record in records} != set(SPLITS):
        raise ValueError(f"Manifest must contain all three partitions: {manifest}")
    if any(len(splits) != 1 for splits in seed_splits.values()):
        raise ValueError("A generator seed occurs in more than one partition")
    if any(probabilities != {1, 2} for probabilities in paired.values()):
        raise ValueError("Each background scenario must include both p01 and p02")
    return tuple(sorted(records, key=lambda r: (SPLITS.index(r.split), r.seed, r.probability_index, int(r.flow_name))))


def configured_scenarios(config, split: str) -> tuple[CatalogScenario, ...]:
    """取得目前場景目錄中屬於指定分割的紀錄。"""
    catalog = getattr(config.environment, "scenario_catalog", ())
    return tuple(record for record in catalog if record.split == split)


def discover_scenario_catalog(root: Path) -> tuple[CatalogScenario, ...]:
    """Read available partitions directly, including a testing-only dataset."""
    root = Path(root).resolve()
    records = []
    seed_splits = defaultdict(set)
    for split in SPLITS:
        data = root / f"{split}_data"
        if not data.exists():
            continue
        backgrounds = {}
        cases = {}
        for path in sorted(data.glob("*.rou.xml")):
            background = re.fullmatch(r"output_(\d+)_(\d+)\.rou\.xml", path.name)
            ev = re.fullmatch(r"ev_(\d+)_p0([12])_(\d+)\.rou\.xml", path.name)
            if background:
                flow, seed = background.groups()
                key = (flow, int(seed))
                if key in backgrounds:
                    raise ValueError(f"Duplicate background scenario: {path}")
                backgrounds[key] = path
            elif ev:
                flow, probability, seed = ev.groups()
                key = (flow, int(seed))
                variants = cases.setdefault(key, {})
                probability = int(probability)
                if probability in variants:
                    raise ValueError(f"Duplicate EV scenario: {path}")
                variants[probability] = path
            else:
                raise ValueError(f"Unrecognized scenario filename: {path}")
        if not cases:
            raise ValueError(f"No EV scenarios found in {data}")
        for key in backgrounds.keys() | cases.keys():
            if key not in backgrounds:
                raise FileNotFoundError(f"Missing background route for {split} scenario: {key}")
            if set(cases.get(key, {})) != {1, 2}:
                raise ValueError(f"Each background scenario must include both p01 and p02: {split}, {key}")
        for (flow, seed), variants in cases.items():
            seed_splits[seed].add(split)
            for probability, ev in variants.items():
                ids = [v.get("id", "") for v in ET.parse(ev).getroot().findall("vehicle")
                       if v.get("id", "").startswith("EV")]
                if not ids or len(ids) != len(set(ids)):
                    raise ValueError(f"EV IDs must be present and unique: {ev}")
                goal = root / f"{split}_data_goal" / f"goal_ev_{flow}_p0{probability}_{seed}.json"
                goals = json.loads(goal.read_text(encoding="utf-8"))
                if not isinstance(goals, list) or len(goals) != len(ids):
                    raise ValueError(f"Goal/EV count mismatch: {goal}")
                records.append(CatalogScenario(split, flow, probability, seed,
                                               backgrounds[(flow, seed)], ev, goal, len(ids)))
    if not records:
        raise ValueError(f"No scenario partitions found in {root}")
    if any(len(splits) != 1 for splits in seed_splits.values()):
        raise ValueError("A generator seed occurs in more than one partition")
    return tuple(sorted(records, key=lambda r: (SPLITS.index(r.split), r.seed,
                                              r.probability_index, int(r.flow_name))))


def load_dataset_catalog(root: Path) -> tuple[CatalogScenario, ...]:
    """Keep existing explicit manifests compatible; otherwise scan folders."""
    root = Path(root)
    manifest = root / "scenario_manifest.csv"
    if manifest.is_file():
        return load_scenario_catalog(manifest)
    return discover_scenario_catalog(root)
