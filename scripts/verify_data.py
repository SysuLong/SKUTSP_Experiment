"""Check packaged hashes and actual window/split structure without changing data."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--skip-hashes', action='store_true')
    parser.add_argument('--output', type=Path, default=ROOT/'outputs/data_verification.json')
    opts = parser.parse_args()
    manifest = json.loads((ROOT/'data/manifest.json').read_text(encoding='utf-8'))
    report = {'datasets':{}, 'errors':[]}
    for label, spec in manifest['datasets'].items():
        folder = ROOT/'data'/label
        ds = {'splits':{}, 'overlap':{}}
        skus, targets = {}, {}
        for f in spec['files']:
            path = folder/f['file']
            if not path.exists():
                report['errors'].append('Missing '+str(path))
                continue
            if not opts.skip_hashes and digest(path) != f['sha256']:
                report['errors'].append('SHA256 mismatch: '+str(path))
        for role, split in [('train','train'),('validation','test'),('test','pred')]:
            path = folder/('data_'+split+'.csv')
            if not path.exists():
                continue
            df = pd.read_csv(path,usecols=['sku_id','store_id','date','num'],dtype={'sku_id':str,'store_id':str})
            block = spec['history'] + spec['horizon']
            n, remainder = divmod(len(df),block)
            if remainder:
                report['errors'].append('Incomplete window: '+str(path))
                continue
            keys = df[['sku_id','store_id']].to_numpy().reshape(n,block,2)
            mixed = int(np.any(keys != keys[:,:1,:],axis=(1,2)).sum())
            dates = pd.to_datetime(df['date']).to_numpy().reshape(n,block)
            bad_time = int(np.any(np.diff(dates,axis=1) != np.timedelta64(30,'D'),axis=1).sum())
            if mixed or bad_time:
                report['errors'].append('Invalid block structure: '+str(path))
            indices=(np.arange(n)[:,None]*block+np.arange(spec['history'],block)).reshape(-1)
            skus[role]=set(df['sku_id'])
            targets[role]=set(pd.util.hash_pandas_object(df.iloc[indices][['sku_id','store_id','date']],index=False))
            ds['splits'][role]={'file':path.name,'windows':n,'unique_products':len(skus[role]),
                                'mixed_product_store_blocks':mixed,'invalid_time_blocks':bad_time}
        for a,b in itertools.combinations(skus,2):
            ds['overlap'][a+'__'+b]={'products':len(skus[a]&skus[b]),'target_identities':len(targets[a]&targets[b])}
        report['datasets'][label]=ds
    opts.output.parent.mkdir(parents=True,exist_ok=True)
    opts.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2))
    if report['errors']:
        raise SystemExit(1)


if __name__=='__main__':
    main()
