"""Direct multi-horizon XGBoost forecasts from historical SKUPool windows."""
from datetime import datetime
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def load_split(root,split,history,means,columns=None):
    frame=pd.read_csv(root/('data_'+split+'.csv'),dtype={'sku_id':str,'store_id':str})
    block=history+3
    n,remainder=divmod(len(frame),block)
    assert remainder==0
    cols=columns or [c for c in frame.columns if c not in ['sku_id','store_id','date']]
    identifiers=frame[['sku_id','store_id']].to_numpy().reshape(n,block,2)
    assert (identifiers==identifiers[:,:1,:]).all()
    scales=np.asarray([means[tuple(key)] for key in identifiers[:,0,:]],dtype=np.float64)
    assert (scales>0).all()
    values=frame[cols].to_numpy(dtype=np.float32).reshape(n,block,len(cols))
    raw_y=values[:,history:,cols.index('num')].astype(np.float64).copy()
    original_y=frame['num'].to_numpy(dtype=np.float64).reshape(n,block)[:,history:]
    values[:,:,cols.index('num')]=np.clip(values[:,:,cols.index('num')]/scales[:,None],0,5)
    x=np.ascontiguousarray(values[:,:history,:].reshape(n,-1))
    dates=pd.to_datetime(frame['date'])
    calendar=np.column_stack([dates.dt.year,dates.dt.month,dates.dt.day,dates.dt.dayofweek,dates.dt.quarter]).astype(np.float32).reshape(n,block,5)[:,history:,:]
    y=values[:,history:,cols.index('num')].copy()
    rows=frame.iloc[(np.arange(n)[:,None]*block+np.arange(history,block)).ravel()][['sku_id','store_id','date','num']].copy().reset_index(drop=True)
    origins=frame.iloc[np.arange(n)*block+history-1]['date'].to_numpy()
    return dict(x=x,calendar=calendar,y=y,truth=original_y,scales=scales,columns=cols,rows=rows,origins=origins)


PROJECT = Path(__file__).resolve().parents[3]


def run(opts):
    config=json.loads((PROJECT/'configs/XGBoost.json').read_text(encoding='utf-8'))
    settings=dict(config['parameters'])
    if opts.config:
        custom=json.loads(opts.config.read_text(encoding='utf-8'))
        settings.update(custom.get('parameters',custom))
    for expression in opts.set:
        key,separator,value=expression.partition('=')
        if not separator or key not in settings:
            raise ValueError('Use --set EXISTING_KEY=JSON; unknown parameter: '+key)
        settings[key]=json.loads(value)
    for option,key in [('epochs','num_boost_round'),('learning_rate','learning_rate'),('patience','early_stopping_rounds')]:
        value=getattr(opts,option)
        if value is not None:settings[key]=value
    seed=config['default_seed'] if opts.seed is None else opts.seed
    settings.update(seed=seed,nthread=opts.threads)
    if opts.show_config:
        print(json.dumps({'model':'XGBoost','dataset':opts.dataset,'seed':seed,'parameters':settings},indent=2))
        return
    if opts.mode not in ['train','smoke']:
        raise ValueError('XGBoost supports --mode train or smoke.')
    root=(opts.data_root or PROJECT/'data'/opts.dataset).resolve()
    suffix=datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    output=(opts.output_dir/'XGBoost' if opts.output_dir else PROJECT/'outputs'/('XGBoost_'+opts.dataset+'_'+suffix)).resolve()
    output.mkdir(parents=True,exist_ok=True)
    if (output/'run.json').exists():
        raise FileExistsError('This directory already contains a run: '+str(output))
    if opts.mode=='smoke':
        from reproducibility.runtime import smoke_data
        root=smoke_data(root,output/'smoke_data',8 if opts.dataset=='A' else 16)
        settings.update(num_boost_round=2,early_stopping_rounds=1)
    num_boost_round=settings.pop('num_boost_round')
    early_stopping_rounds=settings.pop('early_stopping_rounds')
    params=settings
    history=8 if opts.dataset=='A' else 16
    mf=pd.read_csv(root/'sku_store_mean.csv',dtype={'sku_id':str,'store_id':str})
    assert not mf.duplicated(['sku_id','store_id']).any()
    means={(r.sku_id,r.store_id):float(r.num) for r in mf.itertuples(index=False)}
    train=load_split(root,'train',history,means)
    validation=load_split(root,'test',history,means,train['columns'])
    test=load_split(root,'pred',history,means,train['columns'])
    record=dict(model='XGBoost',dataset=opts.dataset,seed=seed,mode=opts.mode,started=datetime.now().isoformat(),
                parameters=params,history=history,horizon=3,num_boost_round=num_boost_round,early_stopping_rounds=early_stopping_rounds,
                input_columns=train['columns'],input_construction='flattened historical covariates and clipped normalized sales; known calendar at each forecast date',
                training_target='sales / supplied SKU-store mean, clipped to [0,5]',
                checkpoint_selection='minimum validation MAE on normalized training target, separately for each horizon',
                split_roles={'train':'train','validation':'test','test':'pred'},xgboost_version=xgb.__version__,
                data_sha256={name:sha(root/name) for name in ['data_train.csv','data_test.csv','data_pred.csv','sku_store_mean.csv']})
    save(output/'run.json',record)
    predictions=[];selection=[];history_rows=[]
    for horizon in range(3):
        matrices=[]
        for split in [train,validation,test]:
            features=np.column_stack([split['x'],split['calendar'][:,horizon,:]])
            matrices.append(xgb.DMatrix(features,label=split['y'][:,horizon],nthread=opts.threads))
        evaluation={}
        model=xgb.train(params,matrices[0],num_boost_round=num_boost_round,evals=[(matrices[0],'train'),(matrices[1],'validation')],
                        early_stopping_rounds=early_stopping_rounds,evals_result=evaluation,verbose_eval=50)
        model.save_model(output/f'horizon_{horizon+1}.ubj')
        prediction=model.predict(matrices[2],iteration_range=(0,model.best_iteration+1)).astype(np.float64)*test['scales']
        predictions.append(prediction)
        selection.append(dict(horizon=horizon+1,best_iteration=int(model.best_iteration),best_score=float(model.best_score),
                              trained_rounds=len(evaluation['validation']['mae'])))
        for epoch in range(len(evaluation['validation']['mae'])):
            history_rows.append(dict(horizon=horizon+1,iteration=epoch+1,train_mae=evaluation['train']['mae'][epoch],
                                     validation_mae=evaluation['validation']['mae'][epoch],train_rmse=evaluation['train']['rmse'][epoch],
                                     validation_rmse=evaluation['validation']['rmse'][epoch]))
    pred=np.column_stack(predictions);truth=test['truth'];error=pred-truth;valid=truth!=0
    assert np.isfinite(pred).all() and np.isfinite(truth).all()
    metrics=dict(MAE=float(np.abs(error).mean()),MSE=float((error**2).mean()),RMSE=float(np.sqrt((error**2).mean())),
                 MRE_percent=float(np.mean(np.abs(error[valid])/truth[valid])*100),WAPE_percent=float(np.abs(error).sum()/np.abs(truth).sum()*100),
                 n_windows=len(truth),n_observations=truth.size,split='test',physical_file='data_pred.csv',
                 target_scale='original CSV sales',prediction_clipping=False,dataset=opts.dataset)
    rows=test['rows'].rename(columns={'date':'target_date','num':'y_true_raw'})
    rows.insert(0,'sample_id',np.repeat(np.arange(len(truth)),3));rows.insert(1,'horizon',np.tile(np.arange(1,4),len(truth)))
    rows['forecast_origin']=np.repeat(test['origins'],3);rows['y_pred_raw']=pred.ravel()
    rows.to_csv(output/'predictions.csv',index=False)
    np.save(output/'pred.npy',pred);np.save(output/'true.npy',truth)
    pd.DataFrame(history_rows).to_csv(output/'loss_history.csv',index=False)
    save(output/'selection.json',selection);save(output/'metrics.json',metrics)
    print(json.dumps(metrics,indent=2),flush=True)
