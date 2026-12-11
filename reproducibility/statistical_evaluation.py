"""Evaluate statistical forecasts and saved SKUTSP forecasts on Dataset B."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from reproducibility.statistical_models import StatisticalForecasters

ROOT=Path(__file__).resolve().parents[1]
MODELS=['Naive','Seasonal_Naive','ETS','AutoARIMA']


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def forecast_window(index,history):
    warnings.filterwarnings('ignore')
    model=StatisticalForecasters(3)
    result={}
    functions={'Naive':lambda:model._naive_model(history,3),
               'Seasonal_Naive':lambda:model._seasonal_naive_model(history,3),
               'ETS':lambda:model._ets_model(history),
               'AutoARIMA':lambda:model._auto_arima_model(history)}
    for name,function in functions.items():
        model.fallback_events=[]
        prediction,lower,upper=function()
        arrays=[np.asarray(a,dtype=np.float64).reshape(3) for a in [prediction,lower,upper]]
        fallback=list(model.fallback_events)
        if not all(np.isfinite(a).all() for a in arrays):
            arrays=list(model._naive_model(history,3))
            fallback.append('nonfinite_result_replaced_with_naive')
        assert (arrays[1]<=arrays[2]).all()
        result[name]=dict(pred=arrays[0],lower=arrays[1],upper=arrays[2],fallback=fallback)
    return index,result


def compute_metrics(pred,lower,upper,truth,scales):
    error=pred-truth
    nonzero=truth!=0
    valid_scale=scales>1e-5
    score=(upper-lower)+40*np.maximum(lower-truth,0)+40*np.maximum(truth-upper,0)
    return dict(MAE=float(np.mean(np.abs(error))),RMSE=float(np.sqrt(np.mean(error**2))),
                MRE_percent=float(np.mean(np.abs(error[nonzero])/truth[nonzero])*100),
                WAPE_percent=float(np.abs(error).sum()/np.abs(truth).sum()*100),
                MASE=float(np.mean(np.mean(np.abs(error),axis=1)[valid_scale]/scales[valid_scale])),
                MSIS=float(np.mean(np.mean(score,axis=1)[valid_scale]/scales[valid_scale])),
                interval_coverage=float(np.mean((lower<=truth)&(truth<=upper))),
                n_windows=len(truth),n_scaled_windows=int(valid_scale.sum()),n_observations=truth.size)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root',type=Path,default=ROOT/'data/B')
    parser.add_argument('--skutsp-predictions',type=Path,required=True,help='pred.npy from a completed SKUTSP Dataset B run; true.npy must be beside it.')
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=8)
    opts=parser.parse_args()
    output=opts.output_dir.resolve();output.mkdir(parents=True,exist_ok=False)
    frame=pd.read_csv(opts.data_root/'data_pred.csv',usecols=['sku_id','store_id','date','num'])
    assert len(frame)%19==0
    values=frame['num'].to_numpy(dtype=np.float64).reshape(-1,19)
    history,truth=values[:,:16],values[:,16:]
    scale=np.mean(np.abs(np.diff(history,axis=1)),axis=1)
    skutsp=np.load(opts.skutsp_predictions,allow_pickle=False)
    assert skutsp.shape==truth.shape
    old_truth=opts.skutsp_predictions.parent/'true.npy'
    assert old_truth.exists() and np.array_equal(np.load(old_truth,allow_pickle=False),truth)
    pred={m:np.empty_like(truth) for m in MODELS};lower={m:np.empty_like(truth) for m in MODELS};upper={m:np.empty_like(truth) for m in MODELS}
    fallbacks=[]
    for var in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:
        os.environ[var]='1'
    with ProcessPoolExecutor(max_workers=opts.workers) as pool:
        tasks=[pool.submit(forecast_window,i,h) for i,h in enumerate(history)]
        completed=0
        for future in as_completed(tasks):
            index,result=future.result()
            for model,record in result.items():
                pred[model][index]=record['pred'];lower[model][index]=record['lower'];upper[model][index]=record['upper']
                if record['fallback']:
                    fallbacks.append(dict(sample_id=index,model=model,events=record['fallback']))
            completed+=1
            if completed%20==0 or completed==len(tasks):
                print(f'Completed {completed}/{len(tasks)} windows',flush=True)
                (output/'progress.json').write_text(json.dumps(dict(completed=completed,total=len(tasks)))+'\n')
    pred['SKUTSP']=skutsp
    width=1.96*float(np.mean(scale))
    lower['SKUTSP']=skutsp-width;upper['SKUTSP']=skutsp+width
    rows=[]
    for horizon in [1,3]:
        for model in MODELS+['SKUTSP']:
            metrics=compute_metrics(pred[model][:,:horizon],lower[model][:,:horizon],upper[model][:,:horizon],truth[:,:horizon],scale)
            rows.append(dict(model=model,horizon=horizon,**metrics))
    np.savez(output/'forecasts.npz',truth=truth,history=history,scale=scale,
             **{m+'_pred':p for m,p in pred.items()},**{m+'_lower':p for m,p in lower.items()},**{m+'_upper':p for m,p in upper.items()})
    pd.DataFrame(rows).to_csv(output/'metrics.csv',index=False)
    (output/'metrics.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')
    record=dict(dataset='B',history=16,forecast_horizon=3,evaluation_horizons=[1,3],n_windows=len(truth),
                single_month_definition='First lead of the same three-month forecast for every model.',
                scaling_lag=1,denominator='Mean absolute consecutive historical sales differences within each forecast window.',
                zero_scale_threshold=1e-5,point_metrics_include_all_windows=True,
                scaled_metrics_exclude_zero_scale_windows=int(np.sum(scale<=1e-5)),
                interval_alpha=0.05,skutsp_interval='prediction +/- 1.96 * mean historical naive MAE across test histories',
                skutsp_interval_half_width=width,statistical_intervals='Source forecasting routines: historical differences, fitted ETS residuals, or AutoARIMA intervals.',
                data_sha256=sha(opts.data_root/'data_pred.csv'),skutsp_prediction_sha256=sha(opts.skutsp_predictions),
                fallback_events=fallbacks)
    (output/'run.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
    print(pd.DataFrame(rows).to_string(index=False),flush=True)


if __name__=='__main__':
    main()
