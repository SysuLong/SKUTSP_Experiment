"""Run all models on both datasets with explicit, recorded GPU assignments."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
MODELS = ['SKUTSP', 'ModernTCN', 'Crossformer', 'TPGN',
          'TimeMixer', 'DLinear', 'iTransformer', 'PatchTST']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpus', nargs='+', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--models', nargs='+', choices=MODELS, default=MODELS)
    parser.add_argument('--datasets', nargs='+', choices=['A', 'B'], default=['A', 'B'])
    opts = parser.parse_args()
    destination = opts.output.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    status_file = destination / 'suite_status.json'
    if status_file.exists():
        raise FileExistsError('Choose a new output directory; existing runs are preserved.')
    patience = {m: (json.loads((ROOT/'configs'/(m+'.json')).read_text())['parameters']['patience']
                    if m == 'SKUTSP' else opts.epochs + 1) for m in opts.models}
    queue = [{'model': m, 'dataset': d, 'state': 'queued', 'attempts': [], 'patience': patience[m]}
             for m in opts.models for d in opts.datasets]
    active = {}
    env = dict(os.environ, PYTHONUTF8='1', PYTHONUNBUFFERED='1', MPLBACKEND='Agg',
               OMP_NUM_THREADS='2', MKL_NUM_THREADS='2')

    def save():
        payload = {'epochs': opts.epochs, 'patience_by_model': patience,
                   'checkpoint_selection': 'lowest validation loss',
                   'created': started, 'updated': datetime.now().isoformat(),
                   'gpu_slots': opts.gpus, 'jobs': queue}
        temporary = status_file.with_suffix('.tmp')
        temporary.write_text(json.dumps(payload, indent=2) + '\n', encoding='utf-8')
        temporary.replace(status_file)

    started = datetime.now().isoformat()
    while True:
        for gpu, (process, stream, job, attempt) in list(active.items()):
            code = process.poll()
            log_path = Path(attempt['log'])
            if log_path.exists():
                # Reading only the tail keeps monitoring inexpensive.
                with log_path.open('rb') as log:
                    log.seek(max(0, log_path.stat().st_size - 40000))
                    tail = log.read().decode('utf-8', errors='replace')
                epochs = re.findall(r'Epoch:\s*(\d+)', tail)
                if epochs:
                    job['epoch'] = int(epochs[-1])
            if code is None:
                continue
            stream.close()
            attempt.update(exit_code=code, ended=datetime.now().isoformat(),
                           elapsed_seconds=round(time.time() - attempt['start_timestamp'], 1))
            metrics_file = Path(attempt['artifacts']) / 'metrics.json'
            if code == 0 and metrics_file.exists():
                job['state'] = 'completed'
                job['metrics'] = json.loads(metrics_file.read_text(encoding='utf-8'))
            elif 'out of memory' in tail.lower() and len(job['attempts']) < 5:
                job['state'] = 'queued'
                original = json.loads((ROOT/'configs'/(job['model']+'.json')).read_text())['parameters']['batch_size']
                job['batch_size'] = max(1, job.get('batch_size', original)//2)
                attempt['retry_reason'] = 'CUDA out of memory; halved batch size, restarted from initial seed.'
            else:
                job['state'] = 'failed'
            print(job['state'], job['model'], job['dataset'], 'GPU', gpu, flush=True)
            del active[gpu]
        for gpu in opts.gpus:
            if gpu in active:
                continue
            job = next((j for j in queue if j['state'] == 'queued'), None)
            if job is None:
                break
            number = len(job['attempts']) + 1
            name = '{}_{}_attempt{}'.format(job['model'], job['dataset'], number)
            folder = destination / name
            script = 'main.py' if job['model'] == 'SKUTSP' else 'run_baselines.py'
            cmd = [sys.executable, '-X', 'utf8', '-u', str(ROOT/script),
                   '--dataset', job['dataset'], '--device', 'cuda:'+str(gpu),
                   '--epochs', str(opts.epochs), '--patience', str(job['patience']),
                   '--threads', '2', '--output-dir', str(folder)]
            if job['model'] == 'SKUTSP':
                cmd += ['--feature-mode', 'memd', '--prepare']
            else:
                cmd += ['--model', job['model']]
            if 'batch_size' in job:
                cmd += ['--batch-size', str(job['batch_size'])]
            log_path = destination/(name+'.log')
            artifacts = folder if job['model']=='SKUTSP' else folder/job['model']
            attempt = {'command': cmd, 'gpu': gpu, 'log': str(log_path),
                       'artifacts': str(artifacts), 'started': datetime.now().isoformat(),
                       'start_timestamp': time.time()}
            stream = log_path.open('w', encoding='utf-8')
            process = subprocess.Popen(cmd, cwd=str(ROOT), env=env,
                                       stdout=stream, stderr=subprocess.STDOUT)
            attempt['pid'] = process.pid
            job['attempts'].append(attempt)
            job['state'] = 'running'
            active[gpu] = (process, stream, job, attempt)
            print('started', job['model'], job['dataset'], 'GPU', gpu, 'PID', process.pid, flush=True)
        save()
        if not active and not any(j['state']=='queued' for j in queue):
            break
        time.sleep(10)
    if any(j['state'] != 'completed' for j in queue):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
