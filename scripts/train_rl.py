"""Run verl GRPO locally or on a Slurm-managed Ray cluster."""
import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml


PROJECT_DIR = Path(__file__).resolve().parents[1]


def hydra_arguments(config):
    """Flatten dictionaries so Hydra parses environment keys as config keys."""
    arguments = []
    for key, value in config.items():
        if isinstance(value, dict):
            children = {f'{key}.{child}': item for child, item in value.items()}
            arguments.extend(hydra_arguments(children))
        elif key == 'model_engine':
            arguments.append('model_engine=' + value)
        else:
            arguments.append('++' + key + '=' + json.dumps(value, separators=(',', ':')))
    return arguments


def prepare_launch(config, overrides, environ, stamp):
    config = dict(config)
    for override in overrides:
        key, separator, value = override.partition('=')
        if not separator or not key:
            raise ValueError(f'Expected --set key=value, got {override!r}')
        config[key] = yaml.safe_load(value)

    output = Path(config['trainer.default_local_dir']).resolve()
    config['trainer.default_local_dir'] = str(output)
    for key in ('data.train_files', 'data.val_files',
                'actor_rollout_ref.rollout.agent.agent_loop_config_path'):
        value = config.get(key)
        if isinstance(value, list):
            config[key] = [str(Path(path).resolve()) for path in value]
        elif value is not None:
            config[key] = str(Path(value).resolve())

    env = dict(environ)
    if 'CUDA_VISIBLE_DEVICES' in env:
        # Some Slurm GPU steps export AMD visibility variables on NVIDIA nodes.
        # verl rejects ROCR together with CUDA; retain the allocated CUDA mask.
        env.pop('ROCR_VISIBLE_DEVICES', None)
        env.pop('HIP_VISIBLE_DEVICES', None)
    env['PATH'] = str(Path(sys.executable).parent) + os.pathsep + env.get('PATH', '')
    python_paths = [str(PROJECT_DIR / 'src')]
    python_paths.extend(path for path in env.get('PYTHONPATH', '').split(os.pathsep)
                        if path and path not in python_paths)
    env['PYTHONPATH'] = os.pathsep.join(python_paths)
    env.update(
        GENCAT_RL_RUN=str(output),
        GENCAT_DATA=str(Path(env.get('GENCAT_DATA', 'data/processed/dass42')).resolve()),
        TOKENIZERS_PARALLELISM='false',
        OMP_NUM_THREADS='1',
        TENSORBOARD_DIR=str(output / 'tensorboard'),
        VERL_FILE_LOGGER_PATH=str(output / f'metrics_{stamp}.jsonl'),
    )

    # Existing Ray daemons do not inherit environment changes made by this driver.
    runtime_env = dict(config.get('ray_kwargs.ray_init.runtime_env.env_vars', {}))
    if 'CUDA_VISIBLE_DEVICES' in env:
        runtime_env.pop('ROCR_VISIBLE_DEVICES', None)
        runtime_env.pop('HIP_VISIBLE_DEVICES', None)
    for key in ('GENCAT_RL_RUN', 'GENCAT_DATA', 'PYTHONPATH', 'PATH',
                'TENSORBOARD_DIR', 'VERL_FILE_LOGGER_PATH',
                'TOKENIZERS_PARALLELISM', 'OMP_NUM_THREADS'):
        runtime_env[key] = env[key]
    config['ray_kwargs.ray_init.runtime_env.env_vars'] = runtime_env

    address = env.get('RAY_ADDRESS') or config.get('ray_kwargs.ray_init.address')
    if address and address != 'local':
        config['ray_kwargs.ray_init.address'] = address
        config['ray_kwargs.ray_init.num_cpus'] = None
    elif config['trainer.nnodes'] > 1:
        raise ValueError('Multi-node training requires the Slurm Ray cluster address')
    elif address == 'local' or env.get('SLURM_JOB_ID'):
        # Ray's address=None also discovers /tmp/ray/ray_current_cluster. On a
        # shared Slurm node this can attach to somebody else's remaining GCS.
        config['ray_kwargs.ray_init.address'] = 'local'
        if env.get('SLURM_JOB_ID'):
            config.setdefault('ray_kwargs.ray_init._temp_dir',
                              f'/tmp/gencat_{os.getuid()}_{env["SLURM_JOB_ID"]}')
            config.setdefault('ray_kwargs.ray_init.include_dashboard', False)

    command = [sys.executable, '-m', 'gencat.verl_train', *hydra_arguments(config)]
    return config, command, env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/train/grpo_verl_vllm.yaml')
    parser.add_argument('--set', action='append', default=[], metavar='KEY=VALUE')
    parser.add_argument('--write-config', type=Path)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    source = yaml.safe_load(Path(args.config).read_text())
    config, command, env = prepare_launch(source, args.set, os.environ, stamp)
    if args.write_config:
        args.write_config.parent.mkdir(parents=True, exist_ok=True)
        args.write_config.write_text(yaml.safe_dump(config, sort_keys=False))
    if args.dry_run:
        print(json.dumps(command, indent=2))
        return

    output = Path(config['trainer.default_local_dir'])
    output.mkdir(parents=True, exist_ok=True)
    record = {
        'command': command, 'config': config, 'start_utc': stamp,
        'slurm_job_id': env.get('SLURM_JOB_ID'),
        'slurm_nodes': env.get('SLURM_JOB_NODELIST'),
        'ray_address': config.get('ray_kwargs.ray_init.address'),
    }
    path = output / f'launch_{stamp}.json'
    path.write_text(json.dumps(record, indent=2) + '\n')
    start = time.perf_counter()
    try:
        result = subprocess.run(command, env=env)
        record['returncode'] = result.returncode
        result.check_returncode()
    except BaseException as error:
        record['error'] = repr(error)
        raise
    finally:
        record['wall_seconds'] = time.perf_counter() - start
        path.write_text(json.dumps(record, indent=2) + '\n')


if __name__ == '__main__':
    main()
