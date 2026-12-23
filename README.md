# Intrusion Detection Pattern Miner

A Python pipeline that merges flow-based intrusion detection datasets, trains tree models on them, exports readable decision-tree rules, and optionally asks an LLM to turn those rules into candidate Snort/Suricata signatures.

This is a data analysis project. It does not capture packets, run live detection or validate generated signatures against a real IDS.

## What the pipeline does

1. **Merge raw data.** Reads `.csv` and WEKA `.arff` files under `Data/`, normalizes column headers, maps known aliases to canonical feature names and concatenates the rows. The column map targets CIC-IDS2017 `MachineLearningCSV` exports such as `Flow ID`, `Source IP`, `Destination Port`, `Flow Duration`, `Fwd Packets/s`, `Label` and related fields.
2. **Clean and encode.** Drops rows without a label, label-encodes the class column, removes identifier fields (`src_ip`, `dst_ip`, `flow_id`, `timestamp`), one-hot encodes `protocol`, converts the remaining features to numbers, replaces infinite values with NaN, fills gaps with column medians and drops columns that are entirely empty.
3. **Train and evaluate.** Splits the data into train and test sets (80/20 by default, stratified when every class has at least two rows), trains the selected models and writes a classification report for each.
4. **Export rules.** A decision tree is exported with `sklearn.tree.export_text`. Random forest exports the text of one estimator. XGBoost exports the first three boosted trees from `get_dump`.
5. **Optional LLM step.** With `--generate-ids-rules` and an OpenRouter API key, the tree rules are sent to a chat model that returns candidate Snort/Suricata rules. The prompt tells the model to flag patterns that cannot be expressed as payload signatures instead of inventing content.

## Dataset

The dataset is not included in the repository. The code was written around the CIC-IDS2017 CSV exports. Download the dataset from the official source, then put the generated CSV files in `Data/`:

```text
Data/
  Monday-WorkingHours.pcap_ISCX.csv
  Tuesday-WorkingHours.pcap_ISCX.csv
  ...
```

Expected columns are listed in `COLUMN_MAPPING` in `index.py`. Matching ignores case and surrounding spaces. Extra columns are dropped. ARFF files work when their attribute names match the same map, so other datasets need their column names added to the map first. `.log` files are listed as skipped and not parsed.

No accuracy or benchmark numbers are claimed here. Results depend on the dataset version, which attack classes are present and how the rows are split. Every run writes its own metrics to `Results/metrics.json`, and the repository ignores that folder.

## Setup

Requires Python 3.10 or newer.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

Merge raw files and train a decision tree:

```bash
python index.py --data-dir ./Data --models dt
```

Reuse a previously merged CSV:

```bash
python index.py --preprocessed ./Results/final_preprocessed.csv --models dt,rf
```

Generate candidate IDS rules after training:

```bash
cp .env.example .env
# add OPENROUTER_API_KEY to .env
python index.py --preprocessed ./Results/final_preprocessed.csv --models dt --generate-ids-rules
```

Options:

| Option | Default | Purpose |
|--------|---------|---------|
| `--data-dir` | `./Data` | Folder containing raw CSV/ARFF files |
| `--preprocessed` | none | Use an existing merged CSV and skip reading `--data-dir` |
| `--output-dir` | `./Results` | Folder for merged data, rule files, reports and metrics |
| `--models` | `dt` | Comma-separated subset of `dt`, `rf`, `xgb` |
| `--max-depth` | `10` | Maximum depth for decision tree and random forest (XGBoost is capped at 6) |
| `--test-size` | `0.2` | Test split fraction |
| `--random-state` | `42` | Seed for the split and model training |
| `--tree-index` | `0` | Random forest estimator exported as rules |
| `--generate-ids-rules` | off | Call OpenRouter with the exported rules |
| `--llm-model` | `OPENROUTER_MODEL` or `mistralai/devstral-2512:free` | OpenRouter model ID |

## Outputs

Files are written to `Results/`:

| File | Contents |
|------|----------|
| `final_preprocessed.csv` | Merged and column-mapped raw rows, written when reading `--data-dir` |
| `decision_tree_rules.txt` | Text tree from the decision tree model |
| `random_forest_tree_<n>_rules.txt` | Text tree of one random forest estimator |
| `xgboost_trees.txt` | First three XGBoost trees in text form |
| `classification_report_<model>.txt` | Precision, recall, F1 and support per class |
| `metrics.json` | Row counts, class list, feature count and classification reports |
| `generated_ids_rules.txt` | LLM response, only when `--generate-ids-rules` runs with a valid key |

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

The tests build small synthetic CSVs and an ARFF file in temporary folders. They cover column mapping, merging, encoding, artifact creation, the missing-data error path and the skipped LLM call when no key is set. The synthetic accuracy in tests only checks that the plumbing works.

## Limitations

- Tree rules split on flow statistics such as `fwd_packets_per_s <= 12.5`. Snort/Suricata signatures usually match packet bytes or simple header fields, so an LLM cannot reliably convert most flow splits into deployable rules. Treat `generated_ids_rules.txt` as unverified drafts and test any rule before use.
- The LLM output is not parsed, linted or tested against a running IDS.
- Protocol is the only categorical feature that is one-hot encoded. Other non-numeric fields become NaN and are imputed or dropped.
- Column medians are computed on the whole dataset before the train/test split.
- The class encoding uses `LabelEncoder`, so class indices follow alphabetical label order. The mapping is written to `metrics.json`.
- No model files are saved, and there is no cross-validation, threshold tuning or probability calibration.
- The merge loads each file into memory after chunked reading, so very large datasets need more RAM than the chunk size suggests.
- Log files and raw packet captures are not supported.

## License

MIT. See `LICENSE`.
