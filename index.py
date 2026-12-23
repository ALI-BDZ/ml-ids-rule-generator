"""Train tree-based models on flow data and optionally turn tree rules into IDS rules.

The pipeline has three stages:

1. Merge raw CIC-IDS2017 style CSV or ARFF files from --data-dir into one
   preprocessed CSV and keep the columns listed in COLUMN_MAPPING.
2. Encode the label, one-hot encode the protocol column, impute numeric gaps
   with column medians and split the data into train and test sets.
3. Train the selected models, write classification reports and export tree
   rules. If --generate-ids-rules is set and an OpenRouter key is available,
   send the tree rules to an LLM and save the suggested Snort/Suricata rules.

Example:
    python index.py --data-dir ./Data --models dt
    python index.py --preprocessed ./Results/final_preprocessed.csv --models dt --generate-ids-rules
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, export_text

# Canonical column name -> header variants seen in exported flow datasets.
# Comparison is case-insensitive and ignores surrounding whitespace.
COLUMN_MAPPING: dict[str, list[str]] = {
    # IPs and ports
    "src_ip": ["Source IP", "Src IP", "src_ip", "src ip"],
    "dst_ip": ["Destination IP", "Dst IP", "dst_ip", "dst ip"],
    "src_port": ["Source Port", "Src Port", "src_port", "src port"],
    "dst_port": ["Destination Port", "Dst Port", "dst_port", "dst port"],
    "protocol": ["Protocol"],
    # Flow counters
    "flow_duration": ["Flow Duration"],
    "total_fwd_packets": ["Total Fwd Packets", "Fwd Packets"],
    "total_bwd_packets": ["Total Backward Packets", "Bwd Packets"],
    "total_length_fwd": ["Total Length of Fwd Packets", "Total Length Fwd Packets"],
    "total_length_bwd": ["Total Length of Bwd Packets", "Total Length Bwd Packets"],
    "fwd_pkt_len_max": ["Fwd Packet Length Max"],
    "fwd_pkt_len_min": ["Fwd Packet Length Min"],
    "fwd_pkt_len_mean": ["Fwd Packet Length Mean"],
    "fwd_pkt_len_std": ["Fwd Packet Length Std"],
    "bwd_pkt_len_max": ["Bwd Packet Length Max"],
    "bwd_pkt_len_min": ["Bwd Packet Length Min"],
    "bwd_pkt_len_mean": ["Bwd Packet Length Mean"],
    "bwd_pkt_len_std": ["Bwd Packet Length Std"],
    "flow_bytes_per_s": ["Flow Bytes/s"],
    "flow_packets_per_s": ["Flow Packets/s"],
    "fwd_packets_per_s": ["Fwd Packets/s"],
    "bwd_packets_per_s": ["Bwd Packets/s"],
    # Inter-arrival times
    "flow_iat_mean": ["Flow IAT Mean"],
    "flow_iat_std": ["Flow IAT Std"],
    "flow_iat_max": ["Flow IAT Max"],
    "flow_iat_min": ["Flow IAT Min"],
    "fwd_iat_total": ["Fwd IAT Total"],
    "fwd_iat_mean": ["Fwd IAT Mean"],
    "fwd_iat_std": ["Fwd IAT Std"],
    "fwd_iat_max": ["Fwd IAT Max"],
    "fwd_iat_min": ["Fwd IAT Min"],
    "bwd_iat_total": ["Bwd IAT Total"],
    "bwd_iat_mean": ["Bwd IAT Mean"],
    "bwd_iat_std": ["Bwd IAT Std"],
    "bwd_iat_max": ["Bwd IAT Max"],
    "bwd_iat_min": ["Bwd IAT Min"],
    # TCP flags
    "fwd_psh_flags": ["Fwd PSH Flags"],
    "bwd_psh_flags": ["Bwd PSH Flags"],
    "fwd_urg_flags": ["Fwd URG Flags"],
    "bwd_urg_flags": ["Bwd URG Flags"],
    "fin_flag_count": ["FIN Flag Count"],
    "syn_flag_count": ["SYN Flag Count"],
    "rst_flag_count": ["RST Flag Count"],
    "psh_flag_count": ["PSH Flag Count"],
    "ack_flag_count": ["ACK Flag Count"],
    "urg_flag_count": ["URG Flag Count"],
    # Packet statistics
    "avg_packet_size": ["Average Packet Size", "Packet Length Mean"],
    "packet_len_std": ["Packet Length Std"],
    "packet_len_var": ["Packet Length Variance"],
    # Other fields
    "label": ["Label", "Attack", "Class"],
    "flow_id": ["Flow ID"],
    "timestamp": ["Timestamp"],
    "active_mean": ["Active Mean"],
    "active_std": ["Active Std"],
    "idle_mean": ["Idle Mean"],
    "idle_std": ["Idle Std"],
}

IDENTIFIER_COLUMNS = ["src_ip", "dst_ip", "flow_id", "timestamp"]
DEFAULT_LLM_MODEL = "mistralai/devstral-2512:free"
MAX_LLM_PATTERN_CHARS = 12_000


@dataclass
class DatasetLoadResult:
    frame: pd.DataFrame
    loaded_files: list[str] = field(default_factory=list)
    skipped_files: list[str] = field(default_factory=list)


def _normalize_column(name: object) -> str:
    return str(name).strip().lower()


def build_reverse_column_map(
    mapping: dict[str, list[str]] | None = None,
) -> dict[str, str]:
    reverse: dict[str, str] = {}
    for canonical, variants in (mapping or COLUMN_MAPPING).items():
        for variant in [canonical, *variants]:
            reverse.setdefault(_normalize_column(name=variant), canonical)
    return reverse


def _canonicalize_columns(frame: pd.DataFrame, reverse_map: dict[str, str]) -> pd.DataFrame:
    renamed: dict[object, str] = {}
    seen: set[str] = set()
    keep: list[object] = []
    for col in frame.columns:
        canonical = reverse_map.get(_normalize_column(col))
        if canonical is None or canonical in seen:
            continue
        renamed[col] = canonical
        seen.add(canonical)
        keep.append(col)
    return frame[keep].rename(columns=renamed)


def read_csv_file(path: Path, reverse_map: dict[str, str], chunksize: int) -> pd.DataFrame:
    """Read a CSV in chunks, falling back to latin-1 when UTF-8 fails."""
    chunks: list[pd.DataFrame] = []
    for encoding in ("utf-8", "latin1"):
        try:
            for chunk in pd.read_csv(path, chunksize=chunksize, encoding=encoding, low_memory=False):
                chunks.append(_canonicalize_columns(chunk, reverse_map))
            break
        except UnicodeDecodeError:
            chunks = []
            continue
    if not chunks:
        return pd.DataFrame()
    return pd.concat(chunks, ignore_index=True)


def parse_arff_file(path: Path) -> pd.DataFrame:
    """Parse a WEKA ARFF file into a DataFrame using stdlib csv for data rows."""
    attributes: list[str] = []
    rows: list[list[str]] = []
    in_data = False
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line or line.startswith("%"):
                continue
            lower = line.lower()
            if not in_data:
                if lower.startswith("@attribute"):
                    parts = line.split(None, 2)
                    if len(parts) >= 2:
                        name = parts[1].strip().strip("'\"")
                        attributes.append(name)
                elif lower.startswith("@data"):
                    in_data = True
                continue
            if lower.startswith("@") or not attributes:
                continue
            values = next(csv.reader([line], skipinitialspace=True))
            if len(values) < len(attributes):
                values.extend([""] * (len(attributes) - len(values)))
            rows.append(values[: len(attributes)])
    if not attributes:
        raise ValueError(f"{path} has no @attribute lines")
    return pd.DataFrame(rows, columns=attributes)


def load_raw_dataset(data_dir: Path, chunksize: int = 100_000) -> DatasetLoadResult:
    """Load and column-map every CSV and ARFF file under data_dir."""
    reverse_map = build_reverse_column_map()
    frames: list[pd.DataFrame] = []
    loaded: list[str] = []
    skipped: list[str] = []

    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    for path in sorted(p for p in data_dir.rglob("*") if p.is_file()):
        suffix = path.suffix.lower()
        if suffix not in {".csv", ".arff", ".txt", ".log"}:
            continue
        try:
            if suffix == ".csv":
                frame = read_csv_file(path, reverse_map, chunksize)
            elif suffix in {".arff", ".txt"}:
                frame = _canonicalize_columns(parse_arff_file(path), reverse_map)
            else:
                skipped.append(f"{path} (log files are not parsed)")
                continue
        except Exception as exc:  # keep going when one file is malformed
            skipped.append(f"{path} ({exc})")
            continue

        if frame.empty or frame.shape[1] == 0:
            skipped.append(f"{path} (no recognized columns or rows)")
            continue
        frames.append(frame)
        loaded.append(str(path))

    if not frames:
        raise ValueError(
            f"No usable CSV or ARFF files found under {data_dir}. "
            "Place CIC-IDS2017 MachineLearningCSV files there or pass --preprocessed."
        )

    merged = pd.concat(frames, ignore_index=True, sort=False)
    expected = list(COLUMN_MAPPING.keys())
    for col in expected:
        if col not in merged.columns:
            merged[col] = np.nan
    merged = merged[expected]
    if merged["label"].isna().all():
        raise ValueError("No label values found. Expected a Label, Attack or Class column.")
    return DatasetLoadResult(frame=merged, loaded_files=loaded, skipped_files=skipped)


def encode_and_prepare_for_ml(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series, dict[str, object]]:
    """Return numeric features X, encoded labels y and preprocessing metadata."""
    if "label" not in df.columns:
        raise ValueError("Label column not found")

    work = df[df["label"].notna()].copy()
    if work.empty:
        raise ValueError("No rows with a label value")

    labels = work["label"].astype(str).str.strip()
    label_encoder = LabelEncoder()
    y = pd.Series(
        label_encoder.fit_transform(labels),
        index=work.index,
        name="label",
        dtype="int64",
    )
    if len(label_encoder.classes_) < 2:
        raise ValueError("At least two label classes are required")

    features = work.drop(columns=["label"])
    features = features.drop(columns=[c for c in IDENTIFIER_COLUMNS if c in features.columns])

    for col in features.columns:
        if col == "protocol":
            continue
        features[col] = pd.to_numeric(features[col], errors="coerce")
    features = features.replace([np.inf, -np.inf], np.nan)

    if "protocol" in features.columns:
        protocol = features["protocol"].astype(str).str.strip()
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        encoded = encoder.fit_transform(protocol.to_frame())
        protocol_columns = [f"protocol={value}" for value in encoder.categories_[0]]
        encoded_frame = pd.DataFrame(
            encoded, columns=protocol_columns, index=features.index, dtype="float64"
        )
        features = pd.concat([features.drop(columns=["protocol"]), encoded_frame], axis=1)

    numeric_columns = [c for c in features.columns if not c.startswith("protocol=")]
    medians = features[numeric_columns].median()
    features[numeric_columns] = features[numeric_columns].fillna(medians)
    # Columns that are entirely missing have a NaN median and stay empty.
    features = features.dropna(axis=1, how="all")
    if features.empty or features.shape[1] == 0:
        raise ValueError("No usable feature columns left after cleaning")

    metadata: dict[str, object] = {
        "classes": [str(c) for c in label_encoder.classes_],
        "label_to_index": {str(c): int(i) for i, c in enumerate(label_encoder.classes_)},
        "feature_names": [str(c) for c in features.columns],
        "rows_used": int(len(features)),
        "rows_dropped_without_label": int(len(df) - len(work)),
    }
    return features.astype("float64"), y, metadata


def split_dataset(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    counts = y.value_counts()
    stratify = y if len(counts) > 1 and counts.min() >= 2 else None
    return train_test_split(
        X, y, test_size=test_size, stratify=stratify, random_state=random_state
    )


def _evaluate_model(
    name: str,
    model: object,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    classes: list[str],
    output_dir: Path,
) -> dict[str, object]:
    predictions = model.predict(X_test)
    labels = list(range(len(classes)))
    report_text = classification_report(
        y_test, predictions, labels=labels, target_names=classes, zero_division=0
    )
    report_dict = classification_report(
        y_test,
        predictions,
        labels=labels,
        target_names=classes,
        output_dict=True,
        zero_division=0,
    )
    print(f"\n=== {name} evaluation ===\n{report_text}")
    (output_dir / f"classification_report_{name}.txt").write_text(report_text, encoding="utf-8")
    return report_dict


def train_decision_tree(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    max_depth: int = 10,
    random_state: int = 42,
) -> tuple[DecisionTreeClassifier, str]:
    model = DecisionTreeClassifier(
        max_depth=max_depth, class_weight="balanced", random_state=random_state
    )
    model.fit(X_train, y_train)
    rules = export_text(model, feature_names=[str(c) for c in X_train.columns])
    return model, rules


def train_random_forest(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    tree_index: int = 0,
    max_depth: int = 10,
    random_state: int = 42,
) -> tuple[RandomForestClassifier, str]:
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=max_depth,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    tree_index = min(max(tree_index, 0), len(model.estimators_) - 1)
    rules = export_text(model.estimators_[tree_index], feature_names=[str(c) for c in X_train.columns])
    return model, rules


def train_xgboost(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_classes: int,
    max_depth: int = 6,
    random_state: int = 42,
) -> tuple[object, str]:
    from xgboost import XGBClassifier

    if n_classes == 2:
        objective, eval_metric = "binary:logistic", "logloss"
    else:
        objective, eval_metric = "multi:softprob", "mlogloss"
    kwargs: dict[str, object] = {}
    if n_classes > 2:
        kwargs["num_class"] = n_classes
    model = XGBClassifier(
        n_estimators=200,
        max_depth=max_depth,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        objective=objective,
        eval_metric=eval_metric,
        random_state=random_state,
        n_jobs=-1,
        **kwargs,
    )
    model.fit(X_train, y_train)
    trees = model.get_booster().get_dump(with_stats=True)
    rules = "\n\n".join(f"Tree {i}:\n{tree}" for i, tree in enumerate(trees[:3]))
    return model, rules


def generate_ids_rules(
    patterns: str,
    api_key: str,
    model: str = DEFAULT_LLM_MODEL,
    max_chars: int = MAX_LLM_PATTERN_CHARS,
) -> str | None:
    """Ask an OpenRouter-hosted model for Snort/Suricata rules from tree patterns."""
    from openai import OpenAI

    snippet = patterns[:max_chars]
    if len(patterns) > max_chars:
        snippet += "\n... (patterns truncated)"

    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)
    prompt = f"""Convert the following machine learning tree patterns into IDS rules in Snort/Suricata format.
Each rule should follow standard syntax with an action, protocol, source and destination addresses and ports,
and options such as msg, content, classtype and priority where the patterns support them.
The patterns are splits on flow features, not exact packet payloads. Where a direct signature is not possible,
say so instead of inventing payload contents.

Patterns:
{snippet}
"""
    try:
        completion = client.chat.completions.create(
            extra_headers={"HTTP-Referer": "https://github.com/ALI-BDZ", "X-Title": "IDS Rule Generator"},
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": "You are a cybersecurity engineer. Convert the supplied flow-feature tree patterns into candidate Snort/Suricata rules, and mark any pattern that cannot be expressed as a packet signature.",
                },
                {"role": "user", "content": prompt},
            ],
        )
        return completion.choices[0].message.content
    except Exception as exc:
        print(f"Error generating IDS rules: {exc}")
        return None


def save_text(content: str | None, filename: Path) -> None:
    if content:
        filename.write_text(content, encoding="utf-8")
        print(f"Saved {filename}")
    else:
        print(f"No content to save for {filename}")


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path("./Data"), help="Folder with raw CSV/ARFF files")
    parser.add_argument(
        "--preprocessed",
        type=Path,
        default=None,
        help="Use an already merged CSV (for example Results/final_preprocessed.csv) instead of loading --data-dir",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("./Results"), help="Folder for models outputs")
    parser.add_argument("--chunksize", type=int, default=100_000, help="CSV rows per chunk while merging")
    parser.add_argument("--test-size", type=float, default=0.2, help="Test split fraction")
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--max-depth", type=int, default=10, help="Max depth for decision tree and random forest")
    parser.add_argument("--models", default="dt", help="Comma-separated models: dt, rf, xgb")
    parser.add_argument("--tree-index", type=int, default=0, help="Random forest tree used for rule export")
    parser.add_argument(
        "--generate-ids-rules",
        action="store_true",
        help="Send exported tree rules to an OpenRouter model (needs OPENROUTER_API_KEY)",
    )
    parser.add_argument(
        "--llm-model",
        default=os.getenv("OPENROUTER_MODEL", DEFAULT_LLM_MODEL),
        help="OpenRouter model ID used for rule generation",
    )
    return parser.parse_args(argv)


def main(argv: Iterable[str] | None = None) -> int:
    load_dotenv()
    args = parse_args(argv)
    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.preprocessed is not None:
        if not args.preprocessed.exists():
            print(f"Preprocessed file not found: {args.preprocessed}")
            return 1
        final_df = pd.read_csv(args.preprocessed)
        print(f"Loaded {len(final_df)} rows from {args.preprocessed}")
    else:
        try:
            result = load_raw_dataset(args.data_dir, chunksize=args.chunksize)
        except (FileNotFoundError, ValueError) as exc:
            print(exc)
            return 1
        final_df = result.frame
        merged_path = output_dir / "final_preprocessed.csv"
        final_df.to_csv(merged_path, index=False)
        print(f"Loaded {len(result.loaded_files)} file(s), merged {len(final_df)} rows")
        for skipped in result.skipped_files:
            print(f"Skipped {skipped}")
        print(f"Wrote {merged_path}")

    try:
        X, y, metadata = encode_and_prepare_for_ml(final_df)
    except ValueError as exc:
        print(exc)
        return 1

    classes: list[str] = metadata["classes"]  # type: ignore[assignment]
    print(f"Rows used: {metadata['rows_used']}, features: {len(metadata['feature_names'])}")
    print(f"Label mapping: {metadata['label_to_index']}")
    print("Class counts: " + ", ".join(f"{k}={v}" for k, v in y.value_counts().sort_index().items()))

    X_train, X_test, y_train, y_test = split_dataset(
        X, y, test_size=args.test_size, random_state=args.random_state
    )
    selected = [m.strip().lower() for m in args.models.split(",") if m.strip()]
    allowed = {"dt", "rf", "xgb"}
    unknown = [m for m in selected if m not in allowed]
    if not selected or unknown:
        print(f"Unknown model selection: {args.models}. Allowed: dt, rf, xgb")
        return 1

    metrics: dict[str, object] = {
        "rows_used": metadata["rows_used"],
        "feature_count": len(metadata["feature_names"]),
        "classes": classes,
        "models": {},
    }
    pattern_sources: list[tuple[str, str]] = []

    for name in selected:
        if name == "dt":
            model, rules = train_decision_tree(
                X_train, y_train, max_depth=args.max_depth, random_state=args.random_state
            )
            save_text(rules, output_dir / "decision_tree_rules.txt")
            pattern_sources.append(("decision_tree", rules))
        elif name == "rf":
            model, rules = train_random_forest(
                X_train, y_train, tree_index=args.tree_index, max_depth=args.max_depth, random_state=args.random_state
            )
            save_text(rules, output_dir / f"random_forest_tree_{args.tree_index}_rules.txt")
            pattern_sources.append(("random_forest", rules))
        else:
            model, rules = train_xgboost(
                X_train, y_train, n_classes=len(classes), max_depth=min(args.max_depth, 6), random_state=args.random_state
            )
            save_text(rules, output_dir / "xgboost_trees.txt")
            pattern_sources.append(("xgboost", rules))

        report = _evaluate_model(name, model, X_test, y_test, classes, output_dir)
        metrics["models"][name] = report  # type: ignore[index]

    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Saved {output_dir / 'metrics.json'}")

    if args.generate_ids_rules:
        api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
        if not api_key:
            print("OPENROUTER_API_KEY is not set; skipping LLM rule generation.")
        elif not pattern_sources:
            print("No tree patterns available for LLM rule generation.")
        else:
            source_name, patterns = pattern_sources[0]
            print(f"Asking {args.llm_model} for IDS rules based on {source_name} patterns...")
            generated = generate_ids_rules(patterns, api_key=api_key, model=args.llm_model)
            save_text(generated, output_dir / "generated_ids_rules.txt")

    print("Pipeline finished.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
