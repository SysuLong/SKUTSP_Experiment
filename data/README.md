# Data

Datasets A and B contain SKUPool windows with history lengths 8 and 16 and a common forecast length of 3. Each row is one 30-day time step. Windows are concatenated in their stored order.

Run `python scripts/prepare_data.py` from the repository root to decompress the included CSV files and verify their checksums.

| File | Role |
|---|---|
| `data_train.csv` | Training |
| `data_test.csv` | Validation |
| `data_pred.csv` | Final testing |
| `sku_store_mean.csv` | SKU/store normalization factors |

Each main CSV contains 87 columns:

- `sku_id`, `store_id`: consistent anonymous identifiers.
- `date`: time-step date.
- `num`: sales target.
- `vec_0` through `vec_49`: precomputed product embeddings.
- Other columns: numerical calendar, selling-season, commercial, advertising, and exchange-rate features.

Identifier substitution preserves row order, numerical values, and dates. The reverse identity mapping is not included. The data are supplied as processed windows; product embeddings and normalization factors are already computed.

`manifest.json` records the ordered schema, row counts, and SHA-256 hashes of the decompressed files. `anonymization.json` describes the identifier format and counts. Run `python scripts/verify_data.py` to check the files and inspect window and split statistics.
