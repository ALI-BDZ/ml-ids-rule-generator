from pathlib import Path

import pandas as pd
import pytest

import index


def make_raw_frame(rows: int = 40) -> pd.DataFrame:
    records = []
    for i in range(rows):
        attack = i % 2 == 1
        records.append(
            {
                " Flow ID": f"flow-{i}",
                " Source IP": "10.0.0.1",
                " Destination IP": "10.0.0.2",
                " Destination Port": 80 if attack else 443,
                " Protocol": "TCP" if i % 4 else "UDP",
                " Flow Duration": 1000 + i * 17,
                " Fwd Packets/s": 5.0 + i,
                " Bwd Packets/s": 2.0 + (i % 5),
                " Flow Bytes/s": 500.0 + i * 3,
                " Unmapped Column": "ignored",
                " Label": "DDoS" if attack else "BENIGN",
            }
        )
    return pd.DataFrame(records)


def write_raw_csv(path: Path, frame: pd.DataFrame) -> None:
    frame.to_csv(path, index=False, encoding="utf-8")


def test_reverse_column_map_keeps_flow_and_direction_rates_apart():
    reverse = index.build_reverse_column_map()
    assert reverse["flow packets/s"] == "flow_packets_per_s"
    assert reverse["fwd packets/s"] == "fwd_packets_per_s"
    assert reverse["bwd packets/s"] == "bwd_packets_per_s"
    assert reverse["label"] == "label"


def test_load_raw_dataset_merges_csv_and_arff(tmp_path):
    raw_dir = tmp_path / "Data"
    raw_dir.mkdir()
    write_raw_csv(raw_dir / "part1.csv", make_raw_frame(10))
    (raw_dir / "part2.arff").write_text(
        "\n".join(
            [
                "@relation flows",
                "@attribute 'Flow Duration' numeric",
                "@attribute Protocol {TCP,UDP}",
                "@attribute Label {BENIGN,DDoS}",
                "@data",
                "2000,TCP,BENIGN",
                "2500,UDP,DDoS",
            ]
        ),
        encoding="utf-8",
    )
    (raw_dir / "notes.log").write_text("unsupported log\n", encoding="utf-8")
    (raw_dir / "README.txt").write_text("plain text without attributes\n", encoding="utf-8")

    result = index.load_raw_dataset(raw_dir, chunksize=5)

    assert len(result.loaded_files) == 2
    assert len(result.frame) == 12
    assert result.frame["label"].value_counts().to_dict() == {"BENIGN": 6, "DDoS": 6}
    assert "unmapped column" not in {c.lower() for c in result.frame.columns}
    assert any("notes.log" in item for item in result.skipped_files)
    assert any("README.txt" in item for item in result.skipped_files)
    assert result.frame["protocol"].iloc[-1] == "UDP"


def test_encode_and_prepare_for_ml_builds_numeric_features(tmp_path):
    raw_dir = tmp_path / "Data"
    raw_dir.mkdir()
    write_raw_csv(raw_dir / "part1.csv", make_raw_frame(20))
    frame = index.load_raw_dataset(raw_dir).frame

    X, y, metadata = index.encode_and_prepare_for_ml(frame)

    assert len(X) == 20
    assert y.nunique() == 2
    assert metadata["rows_used"] == 20
    assert metadata["label_to_index"] == {"BENIGN": 0, "DDoS": 1}
    assert "protocol=TCP" in X.columns
    assert "protocol=UDP" in X.columns
    assert "protocol" not in X.columns
    assert "src_ip" not in X.columns
    assert "flow_id" not in X.columns
    assert "fwd_packets_per_s" in X.columns
    assert "bwd_packet_len_max" not in X.columns  # never present in the raw data
    assert not X.isna().any().any()
    assert all(str(dtype) == "float64" for dtype in X.dtypes)


def test_encode_rejects_data_without_enough_classes():
    frame = pd.DataFrame({"flow_duration": [1, 2, 3], "label": ["BENIGN", "BENIGN", "BENIGN"]})
    with pytest.raises(ValueError, match="At least two label classes"):
        index.encode_and_prepare_for_ml(frame)


def test_main_runs_pipeline_and_writes_artifacts(tmp_path, capsys):
    raw_dir = tmp_path / "Data"
    out_dir = tmp_path / "Results"
    raw_dir.mkdir()
    write_raw_csv(raw_dir / "flows.csv", make_raw_frame(80))

    exit_code = index.main(
        [
            "--data-dir",
            str(raw_dir),
            "--output-dir",
            str(out_dir),
            "--models",
            "dt,rf",
            "--random-state",
            "7",
        ]
    )

    assert exit_code == 0
    for name in [
        "final_preprocessed.csv",
        "decision_tree_rules.txt",
        "random_forest_tree_0_rules.txt",
        "classification_report_dt.txt",
        "classification_report_rf.txt",
        "metrics.json",
    ]:
        assert (out_dir / name).exists(), name

    metrics = pd.read_json(out_dir / "metrics.json", typ="series")
    assert metrics["rows_used"] == 80
    assert set(metrics["models"].keys()) == {"dt", "rf"}
    rules = (out_dir / "decision_tree_rules.txt").read_text(encoding="utf-8")
    assert "|---" in rules and "class:" in rules
    assert "Pipeline finished." in capsys.readouterr().out


def test_main_accepts_preprocessed_csv_and_skips_llm_without_key(tmp_path, monkeypatch, capsys):
    raw_dir = tmp_path / "Data"
    out_dir = tmp_path / "Results"
    raw_dir.mkdir()
    write_raw_csv(raw_dir / "flows.csv", make_raw_frame(40))
    merged = index.load_raw_dataset(raw_dir).frame
    preprocessed = tmp_path / "merged.csv"
    merged.to_csv(preprocessed, index=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    exit_code = index.main(
        [
            "--preprocessed",
            str(preprocessed),
            "--output-dir",
            str(out_dir),
            "--models",
            "dt",
            "--generate-ids-rules",
        ]
    )

    assert exit_code == 0
    assert (out_dir / "decision_tree_rules.txt").exists()
    assert not (out_dir / "generated_ids_rules.txt").exists()
    assert "OPENROUTER_API_KEY is not set" in capsys.readouterr().out


def test_main_reports_missing_data_directory(tmp_path, capsys):
    exit_code = index.main(
        ["--data-dir", str(tmp_path / "missing"), "--output-dir", str(tmp_path / "Results")]
    )
    assert exit_code == 1
    assert "Data directory not found" in capsys.readouterr().out
