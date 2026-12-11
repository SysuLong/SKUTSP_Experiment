"""Run one-epoch checks of each model in separate processes."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
MODELS=['SKUTSP','DLinear','Crossformer','iTransformer','PatchTST','ModernTCN','TPGN','TimeMixer']


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',choices=['A','B','both'],default='A')
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--models',nargs='+',choices=MODELS,default=MODELS)
    args=parser.parse_args()
    folder=ROOT/'outputs'/('smoke_suite_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    folder.mkdir(parents=True)
    report=[]
    env=dict(os.environ,PYTHONUTF8='1')
    for dataset in (['A','B'] if args.dataset=='both' else [args.dataset]):
        for model in args.models:
            destination=folder/(model+'_'+dataset)
            cmd=[sys.executable,str(ROOT/('main.py' if model=='SKUTSP' else 'run_baselines.py')),
                 '--dataset',dataset,'--mode','smoke','--feature-mode','raw','--device',args.device,
                 '--output-dir',str(destination)]
            if model!='SKUTSP':
                cmd+=['--model',model]
            log=folder/(model+'_'+dataset+'.log')
            print('Checking '+model+' / '+dataset,flush=True)
            with log.open('w',encoding='utf-8') as out:
                result=subprocess.run(cmd,cwd=str(ROOT),env=env,stdout=out,stderr=subprocess.STDOUT)
            actual=destination if model=='SKUTSP' else destination/model
            metric_file=actual/'metrics.json'
            metrics=json.loads(metric_file.read_text()) if metric_file.exists() else {}
            passed=result.returncode==0 and metrics.get('n_windows')==5 and metrics.get('n_observations')==15
            report.append({'model':model,'dataset':dataset,'passed':passed,'exit_code':result.returncode,
                           'log':str(log.relative_to(ROOT)),'metrics':metrics})
            (folder/'summary.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print('Smoke report: '+str(folder/'summary.json'))
    if not all(r['passed'] for r in report):
        raise SystemExit(1)


if __name__=='__main__':
    main()
