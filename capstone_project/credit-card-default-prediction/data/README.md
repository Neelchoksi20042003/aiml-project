# Data Directory

- **Dataset:** UCI Machine Learning Repository — Default of Credit Card Clients (Dataset ID `350`)
- **Official URL:** https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients
- **Creators:** I-Cheng Yeh and Chih-hao Lien (2009)
- **File used:** `data/raw/default of credit card clients.xls` (Excel BIFF8, header at row index `1`, `30,000` rows × `25` columns)
- **Observation Window:** Billing and repayment history from **April 2005 to September 2005** (`PAY_6..PAY_0`, `BILL_AMT6..1`, `PAY_AMT6..1`); target `default payment next month` records default status in **October 2005**.
- **Identifier Rule:** `ID` (`1..30000`) is a row identifier and **must be excluded** from all predictive pipelines.

## Re-fetching the Dataset (Fresh Clone)

Raw data files are excluded from Git via `.gitignore`. To download `default of credit card clients.xls` into `data/raw/`, run:

```bash
python scripts/download_data.py
```
