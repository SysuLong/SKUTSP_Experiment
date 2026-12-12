import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

PROJECT = Path(__file__).resolve().parents[1]
BASELINES = ['XGBoost', 'Informer', 'DLinear', 'Crossformer', 'iTransformer', 'PatchTST',
             'ModernTCN', 'TPGN', 'TimeMixer']


def main(default_model=None, allowed_models=None):
    parser = argparse.ArgumentParser(description='Run the author-provided SKUTSP and baseline models.')
    choices = allowed_models or ([default_model] if default_model else BASELINES + ['all'])
    parser.add_argument('--model', choices=choices, default=default_model or 'all')
    parser.add_argument('--dataset', choices=['A', 'B'], default='A')
    parser.add_argument('--data-root', type=Path, help='Directory with data_train/test/pred.csv and the average file.')
    parser.add_argument('--config', type=Path, help='JSON config or parameter overrides.')
    parser.add_argument('--device', default='auto', help='auto, cpu, or cuda:0')
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--learning-rate', type=float)
    parser.add_argument('--patience', type=int)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--detect-anomaly', action='store_true', help='Enable slow PyTorch gradient diagnostics.')
    parser.add_argument('--feature-mode', choices=['raw', 'memd', 'emd'], default='memd' if default_model == 'SKUTSP' else 'raw')
    parser.add_argument('--prepare', action='store_true', help='Generate MIF decomposition features in the run directory.')
    parser.add_argument('--mode', choices=['train', 'evaluate', 'smoke'], default='train')
    parser.add_argument('--checkpoint', type=Path, help='Checkpoint from this package; requires the adjacent scaler.npz.')
    parser.add_argument('--output-dir', type=Path, help='New directory for this run; it must not already contain a run.')
    parser.add_argument('--set', action='append', default=[], metavar='KEY=JSON', help='Override a source model parameter, e.g. n_heads=4.')
    parser.add_argument('--show-config', action='store_true', help='Print selected source settings before resolving data-derived input dimensions.')
    options = parser.parse_args()
    if options.model == 'all':
        if options.config or options.checkpoint:
            parser.error('--config and --checkpoint require one selected model')
        failures = []
        original = sys.argv[1:]
        forwarded = []
        skip = False
        for item in original:
            if skip:
                skip = False
                continue
            if item == '--model':
                skip = True
                continue
            if item.startswith('--model='):
                continue
            forwarded.append(item)
        for model in BASELINES:
            command = [sys.executable, str(PROJECT / 'run_baselines.py'), '--model', model] + forwarded
            print('\nRunning ' + model, flush=True)
            if subprocess.run(command, cwd=str(PROJECT), env=dict(os.environ, PYTHONUTF8='1')).returncode:
                failures.append(model)
        if failures:
            raise SystemExit('Failed models: ' + ', '.join(failures))
        return
    if options.feature_mode != 'raw' and options.model != 'SKUTSP':
        parser.error('Decomposition options apply only to SKUTSP.')
    if options.mode == 'evaluate' and not options.checkpoint:
        parser.error('--mode evaluate requires --checkpoint')
    if options.epochs is not None and options.epochs < 1:
        parser.error('--epochs must be positive')
    if options.batch_size is not None and options.batch_size < 1:
        parser.error('--batch-size must be positive')
    if options.model == 'XGBoost':
        from engines.baselines.exp.exp_xgboost import run
    else:
        from reproducibility.runtime import run
    run(options)
