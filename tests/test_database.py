"""Tests for relational database logging and retention status updates."""

from pathlib import Path

from src.database import ChurnDatabase


def test_sqlite_fallback_logs_prediction_and_history(tmp_path: Path):
    db_file = tmp_path / "test_churn.db"
    db = ChurnDatabase(sqlite_path=db_file)

    pid = db.log_prediction(
        customer_id=50001,
        churn_probability=0.875,
        predicted_label="High Risk",
        model_version="random_forest_v1.0",
    )
    assert pid >= 1

    updated = db.update_retention_status(pid, "Contacted")
    assert updated is True

    history = db.get_prediction_history(limit=10)
    assert len(history) == 2
    assert history.iloc[0]["RetentionStatus"] == "Contacted"
    assert history.iloc[1]["RetentionStatus"] == "Pending"
