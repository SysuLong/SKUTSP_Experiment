import csv
from datetime import datetime
import hashlib
import importlib
import json
import os
from pathlib import Path
import random
import shutil
import sys
from types import MethodType, SimpleNamespace

PROJECT = Path(__file__).resolve().parents[1]
META = ['sku_id', 'store_id', 'date']
ROLE_FILES = {'train': 'train', 'validation': 'test', 'test': 'pred'}


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def sha256(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def resolve_parameters(options):
    config = json.loads((PROJECT / 'configs' / (options.model + '.json')).read_text(encoding='utf-8'))
    params = dict(config['parameters'])
    history = 8 if options.dataset == 'A' else 16
    params.update(seq_len=history, in_len=history, pred_len=3, out_len=3,
                  label_len=history // 2, num_workers=options.num_workers,
                  detect_anomaly=options.detect_anomaly)
    if options.mode == 'evaluate' and options.checkpoint and not options.config:
        saved = options.checkpoint.resolve().parent / 'resolved_config.json'
        saved_config = json.loads(saved.read_text(encoding='utf-8'))
        if saved_config['model'] != options.model:
            raise ValueError('Checkpoint model differs from --model.')
        params.update(saved_config['parameters'])
    if options.config:
        custom = json.loads(options.config.read_text(encoding='utf-8'))
        params.update(custom.get('parameters', custom))
    for expression in options.set:
        key, sep, value = expression.partition('=')
        if not sep or key not in params:
            raise ValueError('Use --set EXISTING_KEY=JSON; unknown parameter: ' + key)
        params[key] = json.loads(value)
    for arg, key in [('epochs', 'train_epochs'), ('batch_size', 'batch_size'),
                     ('learning_rate', 'learning_rate'), ('patience', 'patience')]:
        if getattr(options, arg) is not None:
            params[key] = getattr(options, arg)
    if params['seq_len'] != history or params['in_len'] != history or params['pred_len'] != 3 or params['out_len'] != 3:
        raise ValueError('Packaged A/B files require L=8/16 and H=3; rebuild windows before changing these lengths.')
    if params['inverse'] or not params['scale'] or not params['ishuaseavg']:
        raise ValueError('This adapter preserves the source scale=True, inverse=False, ishuaseavg=True training path.')
    if params['train_only'] or params.get('use_amp', False) or params.get('use_sam', False):
        raise ValueError('The packaged validated path uses validation, full precision and the original non-SAM optimizer.')
    seed = config['default_seed'] if options.seed is None else options.seed
    return params, seed


def setup_engine(model):
    engine = PROJECT / 'engines' / ('skutsp' if model == 'SKUTSP' else 'baselines')
    sys.path.insert(0, str(engine))
    return engine


def smoke_data(source, destination, history, minimum_windows=0):
    """Copy a few complete real windows, keeping source files read-only."""
    import pandas as pd
    destination.mkdir(parents=True, exist_ok=False)
    counts = {key:max(count,minimum_windows) for key,count in {'train': 8, 'test': 5, 'pred': 5}.items()}
    for split, count in counts.items():
        frame = pd.read_csv(source / ('data_' + split + '.csv'), nrows=count * (history + 3))
        frame.to_csv(destination / ('data_' + split + '.csv'), index=False)
    shutil.copyfile(source / 'sku_store_mean.csv', destination / 'sku_store_mean.csv')
    return destination


def prepare_features(source, destination, method, params, seed):
    """Prepare MIF input features inside the run directory."""
    from data.mif_preprocessor import MIFPreprocessor
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    destination.mkdir(parents=True, exist_ok=False)
    for name in ['data_train.csv', 'data_test.csv', 'data_pred.csv', 'sku_store_mean.csv']:
        shutil.copyfile(source / name, destination / name)
    processor = MIFPreprocessor(target_column='num', gra_top_k=params['gra_top_k'],
        decomposition_num=params['decomposition_num'], decomposition_method=method)
    try:
        _, features, info = processor.process_all_data(str(destination))
    except SystemExit as error:
        raise RuntimeError('The MIF decomposition routine aborted; check input length and dimensions.') from error
    if not any('IMF' in feature for feature in features):
        raise RuntimeError('Decomposition produced no IMF features; refusing to label the output as decomposed.')
    save_json(destination / 'preprocessing.json', {'method': method, 'seed': seed,
        'features': features, 'details': info,
        'implementation': 'data.mif_preprocessor.MIFPreprocessor'})
    return destination


def make_experiment(model, args):
    if model == 'SKUTSP':
        from exp.exp_SKUTSP import Exp_skutsp
        cls = Exp_skutsp
    elif model == 'Informer':
        from exp.exp_informer import Exp_Informer
        cls = Exp_Informer
    elif model == 'Crossformer':
        from exp.exp_crossformer import Exp_crossformer
        cls = Exp_crossformer
    elif model == 'DLinear':
        from exp.exp_Dlinear import Exp_MainDliner
        cls = Exp_MainDliner
    else:
        from exp.exp_PGN_MTCN import Exp_Main
        cls = Exp_Main
    class PortableExperiment(cls):
        def _acquire_device(self):
            import torch
            device = torch.device('cuda:' + str(self.args.gpu) if self.args.use_gpu else 'cpu')
            print('Using device: ' + str(device))
            return device
    exp = PortableExperiment(args)
    if model == 'SKUTSP':
        import torch
        geometry = args.data_dim * args.in_len / args.seg_len * args.d_model * args.batch_size
        if geometry >= 114 * 4 * 128 * 256 or (args.gpu == 0 and args.in_len == 16 and args.data_dim >= 114):
            from models.HED import scale_block, DecoderLayer
            from torch.utils.checkpoint import checkpoint
            for layer in exp.model.modules():
                if not isinstance(layer, (scale_block, DecoderLayer)):
                    continue
                original_forward = layer.forward
                def forward(this, *inputs, _original=original_forward):
                    if this.training and torch.is_grad_enabled():
                        return checkpoint(_original, *inputs, use_reentrant=False, preserve_rng_state=True)
                    return _original(*inputs)
                layer.forward = MethodType(forward, layer)
    return exp


def attach_loaders(exp, model, feature_mode):
    from torch.utils.data import DataLoader
    from data import data_loader
    cache = {}
    exp._package_phase = 'train'
    def get_data(this, flag, scaler=None):
        # Original trainers request both val and test every epoch. Both are the
        # validation file during training. Final holdout is opened after training.
        role = 'train' if flag == 'train' else ('validation' if this._package_phase == 'train' else 'test')
        if role not in cache:
            physical_flag = {'train': 'train', 'validation': 'val', 'test': 'pred'}[role]
            common = dict(root_path=this.args.root_path, flag=physical_flag,
                          features=this.args.features, target='num', scale=True,
                          cols=this.args.cols, scaler=None if role == 'train' else scaler)
            if model == 'SKUTSP':
                ds = data_loader.Dataset_SKUPool(size=[this.args.in_len, this.args.out_len],
                    data_path='data' if feature_mode == 'raw' else 'data_' + feature_mode, **common)
            elif model == 'Crossformer':
                ds = data_loader.Dataset_Cross(size=[this.args.in_len, this.args.out_len], data_path='data_', **common)
            else:
                ds = data_loader.Dataset_My(size=[this.args.seq_len, this.args.label_len, this.args.pred_len],
                    data_path='data_', inverse=False, timeenc=1, freq=this.args.freq, **common)
            if len(ds) == 0:
                raise ValueError('No complete windows in ' + role)
            cache[role] = ds
        ds = cache[role]
        batch = this.args.batch_size
        loader = DataLoader(ds, batch_size=batch, shuffle=role == 'train',
                            drop_last=(role == 'train' and len(ds) >= batch),
                            num_workers=this.args.num_workers)
        return ds, loader
    exp._get_data_my = MethodType(get_data, exp)
    exp._get_data_SKUPOOL = MethodType(get_data, exp)
    exp._package_cache = cache


def predict_scaled(exp, model, batch):
    import torch
    x = batch[0].float().to(exp.device)
    if model in ['SKUTSP', 'Crossformer', 'DLinear', 'PatchTST', 'ModernTCN']:
        output = exp.model(x)
    else:
        y = batch[1].float().to(exp.device)
        xm = batch[2].float().to(exp.device)
        ym = batch[3].float().to(exp.device)
        decoder = torch.cat([y[:, :exp.args.label_len], torch.zeros_like(y[:, -exp.args.pred_len:])], dim=1)
        if model == 'TimeMixer':
            x, xm, y, ym = exp._Exp_Main__multi_scale_process_inputs(x, xm, y, ym)
        output = exp.model(x, xm, decoder, ym)
    if isinstance(output, tuple):
        output = output[0]
    return output[:, -exp.args.pred_len:, -1]


def evaluate(exp, model, source, destination, dataset_label):
    import numpy as np
    import pandas as pd
    import torch
    exp._package_phase = 'evaluate'
    ds, loader = exp._get_data_my('pred', exp.scaler)
    exp.model.eval()
    predictions = []
    with torch.no_grad():
        for batch in loader:
            scaled = predict_scaled(exp, model, batch).detach().cpu().numpy().astype(np.float64)
            scales = batch[-1].detach().cpu().numpy().reshape(-1, 1)
            restored = (scaled * float(exp.scaler.std[-1]) + float(exp.scaler.mean[-1])) * scales
            predictions.append(restored)
    pred = np.concatenate(predictions)
    raw = pd.read_csv(source / 'data_pred.csv', usecols=META + ['num'], dtype={'sku_id':str, 'store_id':str})
    block = exp.args.seq_len + exp.args.pred_len
    n = len(raw) // block
    if n != len(pred) or len(raw) % block:
        raise ValueError('Prediction count does not match complete final-test windows.')
    target_indices = (np.arange(n)[:, None] * block + np.arange(exp.args.seq_len, block)[None, :]).reshape(-1)
    rows = raw.iloc[target_indices].copy().reset_index(drop=True)
    truth = rows['num'].to_numpy(dtype=float).reshape(n, exp.args.pred_len)
    if not np.isfinite(pred).all() or not np.isfinite(truth).all():
        raise ValueError('Nonfinite forecast or raw target; refusing to report metrics.')
    error = pred - truth
    valid = truth != 0
    denominator = np.abs(truth).sum()
    metrics = {'MAE': float(np.abs(error).mean()), 'MSE': float((error**2).mean()),
               'RMSE': float(np.sqrt((error**2).mean())),
               'MRE_percent': float((np.abs(error[valid]) / truth[valid]).mean() * 100) if valid.any() else None,
               'WAPE_percent': float(np.abs(error).sum() / denominator * 100) if denominator else None,
               'n_windows': n, 'n_observations': int(truth.size), 'split': 'test',
               'physical_file': 'data_pred.csv', 'target_scale': 'original CSV sales',
               'prediction_clipping': False, 'dataset': dataset_label}
    rows = rows.rename(columns={'sku_id': 'sku_id', 'store_id': 'store_id', 'date': 'target_date', 'num': 'y_true_raw'})
    rows.insert(0, 'sample_id', np.repeat(np.arange(n), exp.args.pred_len))
    rows.insert(1, 'horizon', np.tile(np.arange(1, exp.args.pred_len + 1), n))
    origins = raw.iloc[np.arange(n) * block + exp.args.seq_len - 1]['date'].to_numpy()
    rows['forecast_origin'] = np.repeat(origins, exp.args.pred_len)
    rows['y_pred_raw'] = pred.reshape(-1)
    rows.to_csv(destination / 'predictions.csv', index=False)
    np.save(destination / 'pred.npy', pred)
    np.save(destination / 'true.npy', truth)
    save_json(destination / 'metrics.json', metrics)
    return metrics


def run(options):
    if options.checkpoint:
        options.checkpoint = options.checkpoint.resolve()
    params, seed = resolve_parameters(options)
    if options.show_config:
        print(json.dumps({'model': options.model, 'dataset':options.dataset, 'seed':seed,
                          'parameters':params}, ensure_ascii=False, indent=2))
        return
    os.environ.setdefault('MPLBACKEND', 'Agg')
    os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
    import numpy as np
    import pandas as pd
    import torch
    torch.set_num_threads(options.threads)
    setup_engine(options.model)
    if options.device == 'auto':
        device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    else:
        device = options.device
    if device != 'cpu' and not (device.startswith('cuda:') and device.split(':')[1].isdigit()):
        raise ValueError('Use cpu, auto or cuda:0.')
    if device != 'cpu' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable; use --device cpu.')
    params.update(use_gpu=device != 'cpu', use_multi_gpu=False,
                  gpu=int(device.split(':')[1]) if device != 'cpu' else 0)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    raw_root = (options.data_root or PROJECT / 'data' / options.dataset).resolve()
    for filename in ['data_train.csv','data_test.csv','data_pred.csv','sku_store_mean.csv']:
        if not (raw_root / filename).is_file():
            raise FileNotFoundError(raw_root / filename)
    suffix = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    output = options.output_dir or PROJECT / 'outputs' / (options.model + '_' + options.dataset + '_' + suffix)
    if options.model != 'SKUTSP' and options.output_dir:
        output = output / options.model
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'run.json').exists():
        raise FileExistsError('This directory already contains a run: ' + str(output))
    if options.mode == 'smoke':
        raw_root = smoke_data(raw_root, output / 'smoke_data', params['seq_len'],
                              minimum_windows=32 if options.feature_mode != 'raw' else 0)
        params.update(train_epochs=1, batch_size=4, patience=1, num_workers=0)
    feature_root = raw_root
    if options.feature_mode != 'raw':
        missing = [raw_root / ('data_' + s + '_' + options.feature_mode + '.csv') for s in ['train','test','pred']
                   if not (raw_root / ('data_' + s + '_' + options.feature_mode + '.csv')).is_file()]
        if missing:
            if not options.prepare:
                raise FileNotFoundError('Missing ' + str(missing[0]) + '. Use --prepare to generate MIF features, '
                    'or --feature-mode raw for a network-only run.')
            feature_root = prepare_features(raw_root, output / 'prepared_data', options.feature_mode, params, seed)
    params['root_path'] = str(feature_root)
    params['checkpoints'] = str(output / 'checkpoints')
    if options.model == 'SKUTSP':
        name = 'data_train.csv' if options.feature_mode == 'raw' else 'data_train_' + options.feature_mode + '.csv'
        with (feature_root / name).open(encoding='utf-8-sig') as stream:
            columns = next(csv.reader(stream))
        if params['cols'] is None:
            params['cols'] = [c for c in columns if c not in META and c != 'num' and not c.startswith('Unnamed')] + ['num']
        params['use_gra_memd'] = options.feature_mode == 'memd'
        params['use_gra_emd'] = options.feature_mode == 'emd'
    for split in ['train','test','pred']:
        name = 'data_' + split + ('' if options.feature_mode == 'raw' else '_' + options.feature_mode) + '.csv'
        with (feature_root / name).open(encoding='utf-8-sig') as stream:
            header = next(csv.reader(stream))
        missing = set(params['cols']) - set(header)
        if missing:
            raise ValueError('Missing feature columns in ' + name + ': ' + str(sorted(missing)))
    params['cols'] = [c for c in params['cols'] if c != 'num'] + ['num']
    params['enc_in'] = params['dec_in'] = params['data_dim'] = len(params['cols'])
    if options.model == 'TimeMixer':
        params['c_out'] = len(params['cols'])
    args = SimpleNamespace(**params)
    record = {'model':options.model, 'dataset':options.dataset, 'seed':seed, 'mode':options.mode,
              'feature_mode':options.feature_mode, 'parameters':params, 'split_roles':ROLE_FILES,
              'environment':{'python':sys.version, 'torch':torch.__version__, 'numpy':np.__version__, 'pandas':pd.__version__, 'device':device},
              'data_sha256':{name:sha256(raw_root / name) for name in ['data_train.csv','data_test.csv','data_pred.csv','sku_store_mean.csv']}}
    record['feature_sha256'] = {name:sha256(feature_root / name) for name in
        ['data_' + split + ('' if options.feature_mode == 'raw' else '_' + options.feature_mode) + '.csv'
         for split in ['train','test','pred']]}
    save_json(output / 'run.json', record)
    previous_cwd = Path.cwd()
    try:
        os.chdir(output)
        exp = make_experiment(options.model, args)
        attach_loaders(exp, options.model, options.feature_mode)
        if options.mode == 'evaluate':
            ckpt = options.checkpoint.resolve()
            scaler_path = ckpt.parent / 'scaler.npz'
            stats = np.load(scaler_path, allow_pickle=False)
            from utils.tools import StandardScaler
            exp.scaler = StandardScaler()
            exp.scaler.mean, exp.scaler.std = stats['mean'], stats['std']
            state = torch.load(str(ckpt), map_location=exp.device, weights_only=True)
            exp.model.load_state_dict(state)
        else:
            exp.train('model')
            ckpt = output / 'checkpoints/model/checkpoint.pth'
            np.savez(ckpt.parent / 'scaler.npz', mean=exp.scaler.mean, std=exp.scaler.std)
            save_json(ckpt.parent / 'resolved_config.json', {'parameters':params, 'seed':seed, 'model':options.model,
                      'dataset': options.dataset, 'feature_mode': options.feature_mode})
        metrics = evaluate(exp, options.model, raw_root, output, options.dataset)
        print(json.dumps(metrics, indent=2))
        print('Run artifacts: ' + str(output), flush=True)
    finally:
        os.chdir(previous_cwd)
