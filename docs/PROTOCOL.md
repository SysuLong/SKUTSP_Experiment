# Experimental protocol

## Data and features

Dataset A uses 8 history steps and 3 forecast steps; Dataset B uses 16 history steps and 3 forecast steps. Each step spans 30 days. The compressed data expand into preconstructed SKUPool windows. Row ordering, numerical features, dates, and supplied SKU/store mean factors are preserved. Product and store identifiers use consistent anonymous tokens.

`data_train.csv` supplies training, `data_test.csv` supplies validation, and `data_pred.csv` supplies final testing. Training-time nontraining monitors use the validation file. `scripts/verify_data.py` reports file hashes, window structure, and cross-split SKU and target-key intersections.

MIF preprocessing selects GRA channels from training data. MEMD runs separately over each complete supplied split before input and target windows are sliced. The preprocessor uses downsampling, detrending, noise, and interpolation to produce the decomposition features. SKUTSP receives 114 input channels. DLinear uses 1 channel, Crossformer 83, and the remaining neural baselines 21; each count includes sales.

## Training

Model parameters are in `configs/`, and resolved parameters are saved with each run. SKUTSP uses hidden dimension 128, feed-forward dimension 512, 4 attention heads, 3 encoder blocks, 4 decoder levels, dropout 0.1, and batch size 128.

SKUTSP uses AdamW with learning rate 0.0005, weight decay 0.0001, and a cosine learning-rate schedule whose minimum-to-initial ratio is 0.05. It trains for up to 100 epochs with patience 15. Baselines use Adam and their configured learning-rate schedules. The default baseline patience is 101 for a 100-epoch budget. The checkpoint with the lowest validation loss is selected. All models use L1 loss. Default seeds are 42 for SKUTSP and 2023 for baselines.

SKU/store-normalized training targets are clipped to [0, 5]. Final evaluation applies one inverse standardization and the supplied SKU/store scale factor. Targets are the original, unclipped sales values; predictions are not clipped. Every final-test window is evaluated.

## Metrics and outputs

- MAE: mean absolute error over all forecast observations.
- RMSE: square root of mean squared error over all forecast observations.
- MRE (%): 100 times mean absolute relative error over nonzero actual sales.
- WAPE (%): 100 times total absolute error divided by total absolute actual sales.

Each run directory contains the configuration, checkpoint, scaler, losses, prediction and target arrays, and metrics.

## Statistical evaluation

After a Dataset B SKUTSP run:

```bash
python run_statistical_baselines.py --skutsp-predictions outputs/SKUTSP_B/pred.npy --output-dir outputs/statistical --workers 8
```

Evaluation uses all 570 Dataset B test windows. Each statistical model receives 16 observed sales values and forecasts three steps. One-step scores use the first lead of the same three-step forecast.

MASE and MSIS divide each window's error or interval score by its mean absolute lag-1 historical difference, then average across windows. The interval alpha is 0.05. SKUTSP bounds are the prediction plus or minus 1.96 times the mean historical naive MAE across test-window histories. Naive and Seasonal Naive use historical-difference standard deviations; ETS uses fitted residuals, and AutoARIMA uses its forecast intervals. Fallback events are recorded in the output directory's `run.json`.
