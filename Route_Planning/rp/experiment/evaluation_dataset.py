"""RP 評估資料覆寫與來源紀錄；核對覆寫資料仍使用相同路網及 SUMO 設定。

Use a separate dataset for fixed-checkpoint evaluation.
"""
from dataclasses import replace
import hashlib
import json
from pathlib import Path

from .config import resolve_sumo_config
from .scenario_catalog import load_dataset_catalog


def apply_evaluation_data_dir(config, data_dir):
    """覆寫 RP 評估資料來源，先核對路網與 SUMO 設定一致。"""
    if data_dir is None:
        return config
    root=Path(data_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f'Evaluation dataset directory not found: {root}')
    manifest=root/'scenario_manifest.csv'
    catalog=load_dataset_catalog(root)
    if not any(record.split == 'testing' for record in catalog):
        raise ValueError(f'Evaluation dataset has no testing scenarios: {root}')
    net=root/config.paths.net_file.name
    cfg=resolve_sumo_config(root)
    # Changing the node/edge order or SUMO physics would change the experiment,
    # even when an unrelated network happens to have the same tensor dimensions.
    for source,target,label in ((config.paths.net_file,net,'network'),
                                (config.paths.config_file,cfg,'SUMO configuration')):
        if not target.is_file():raise FileNotFoundError(target)
        if hashlib.sha256(source.read_bytes()).digest()!=hashlib.sha256(target.read_bytes()).digest():
            raise ValueError(f'Evaluation override must retain the original {label}: {target}')
    flows={split:tuple(sorted({r.flow_name for r in catalog if r.split==split},key=int))
           for split in ('training','validation','testing')}
    return replace(config,
        paths=replace(config.paths,run_dir=root,config_file=cfg,net_file=net),
        environment=replace(config.environment,
            general_vehicle_flows=tuple(sorted({r.flow_name for r in catalog},key=int)),
            training_vehicle_flows=flows['training'],validation_vehicle_flows=flows['validation'],
            testing_vehicle_flows=flows['testing'],scenario_catalog=catalog,
            scenario_manifest=manifest if manifest.is_file() else None))


def evaluation_dataset_metadata(config):
    """記錄評估資料位置、路網與場景來源，保留排除車輛版本的追溯資訊。"""
    root=config.paths.run_dir
    info={'data_dir':str(root),
          'network_sha256':hashlib.sha256(config.paths.net_file.read_bytes()).hexdigest()}
    manifest=config.environment.scenario_manifest
    if manifest is not None:
        info['scenario_manifest_sha256']=hashlib.sha256(manifest.read_bytes()).hexdigest()
    else:
        info['scenario_source']='partition_folders'
    provenance=root/'counterfactual_manifest.json'
    if provenance.is_file():
        data=json.loads(provenance.read_text(encoding='utf-8'))
        info.update(dataset_version=data['dataset_version'],evaluation_only=data['evaluation_only'],
            ev_totals=data['ev_totals_after'],excluded_testing_evs=[{k:r[k] for k in ('flow_veh_h','penetration','seed','ev_id')}
                                                                  for r in data['removed_vehicles']])
    return info
