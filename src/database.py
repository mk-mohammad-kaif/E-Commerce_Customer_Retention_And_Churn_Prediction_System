"""Database layer supporting MySQL (via environment/secrets) with automatic local SQLite fallback."""

import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from src.config import LOCAL_SQLITE_DB, RETENTION_STATUSES


def _resolve_mysql_url() -> Optional[str]:
    """Read MySQL connection string strictly from environment variables (never hardcoded)."""
    url = os.getenv("MYSQL_URL", "").strip()
    if url:
        return url

    host = os.getenv("MYSQL_HOST", "").strip()
    user = os.getenv("MYSQL_USER", "").strip()
    password = os.getenv("MYSQL_PASSWORD", "").strip()
    database = os.getenv("MYSQL_DATABASE", "").strip()
    port = os.getenv("MYSQL_PORT", "3306").strip()

    if host and user and database:
        return f"mysql+pymysql://{user}:{password}@{host}:{port}/{database}"
    return None


class ChurnDatabase:
    """Relational storage manager for Customer, Prediction, and PredictionHistory records."""

    def __init__(self, sqlite_path: Path = LOCAL_SQLITE_DB) -> None:
        self.sqlite_path = Path(sqlite_path)
        self.backend_name = "SQLite (Local Fallback)"
        self.status_message = "Using local SQLite storage (MySQL credentials/server not configured)."
        self.engine = self._initialize_engine()
        self._ensure_tables()

    def _initialize_engine(self) -> Engine:
        mysql_url = _resolve_mysql_url()
        if mysql_url:
            try:
                engine = create_engine(mysql_url, pool_pre_ping=True)
                with engine.connect() as conn:
                    conn.execute(text("SELECT 1"))
                self.backend_name = "MySQL"
                self.status_message = "Connected to MySQL database via environment configuration."
                return engine
            except Exception as exc:
                self.backend_name = "SQLite (Local Fallback)"
                self.status_message = (
                    f"MySQL connection unavailable ({type(exc).__name__}); using local SQLite fallback."
                )

        self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        return create_engine(f"sqlite:///{self.sqlite_path}")

    def _ensure_tables(self) -> None:
        """Create Customer, Prediction, and PredictionHistory tables if they do not exist."""
        is_mysql = self.backend_name == "MySQL"
        auto_pk = "INT AUTO_INCREMENT PRIMARY KEY" if is_mysql else "INTEGER PRIMARY KEY AUTOINCREMENT"

        ddl_customer = """
        CREATE TABLE IF NOT EXISTS Customer (
            CustomerID INTEGER PRIMARY KEY,
            Churn INTEGER NOT NULL,
            Tenure REAL,
            PreferredLoginDevice VARCHAR(50),
            CityTier INTEGER,
            WarehouseToHome REAL,
            PreferredPaymentMode VARCHAR(50),
            Gender VARCHAR(20),
            HourSpendOnApp REAL,
            NumberOfDeviceRegistered INTEGER,
            PreferedOrderCat VARCHAR(50),
            SatisfactionScore INTEGER,
            MaritalStatus VARCHAR(30),
            NumberOfAddress INTEGER,
            Complain INTEGER,
            OrderAmountHikeFromlastYear REAL,
            CouponUsed INTEGER,
            OrderCount INTEGER,
            DaySinceLastOrder REAL,
            CashbackAmount REAL
        )
        """
        ddl_prediction = f"""
        CREATE TABLE IF NOT EXISTS Prediction (
            PredictionID {auto_pk},
            CustomerID INTEGER,
            PredictionDateTime VARCHAR(40) NOT NULL,
            ChurnProbability REAL NOT NULL,
            PredictedLabel VARCHAR(30) NOT NULL,
            ModelVersion VARCHAR(100) NOT NULL,
            RetentionStatus VARCHAR(30) NOT NULL DEFAULT 'Pending'
        )
        """
        ddl_history = f"""
        CREATE TABLE IF NOT EXISTS PredictionHistory (
            HistoryID {auto_pk},
            PredictionID INTEGER NOT NULL,
            CustomerID INTEGER,
            ChurnProbability REAL NOT NULL,
            PredictedLabel VARCHAR(30) NOT NULL,
            PredictionDateTime VARCHAR(40) NOT NULL,
            ModelVersion VARCHAR(100) NOT NULL,
            RetentionStatus VARCHAR(30) NOT NULL
        )
        """
        with self.engine.begin() as conn:
            conn.execute(text(ddl_customer))
            conn.execute(text(ddl_prediction))
            conn.execute(text(ddl_history))

    def log_prediction(
        self,
        customer_id: Optional[int],
        churn_probability: float,
        predicted_label: str,
        model_version: str,
        retention_status: Optional[str] = None,
    ) -> int:
        """Insert a prediction record and append an immutable audit row to PredictionHistory (NFR-3)."""
        if retention_status is None:
            retention_status = "Pending" if predicted_label == "High Risk" else "Not Needed"
        if retention_status not in RETENTION_STATUSES:
            raise ValueError(f"Invalid RetentionStatus '{retention_status}'. Expected {RETENTION_STATUSES}.")

        timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

        with self.engine.begin() as conn:
            res = conn.execute(
                text(
                    """
                    INSERT INTO Prediction
                        (CustomerID, PredictionDateTime, ChurnProbability, PredictedLabel, ModelVersion, RetentionStatus)
                    VALUES
                        (:customer_id, :dt, :prob, :label, :version, :status)
                    """
                ),
                {
                    "customer_id": customer_id,
                    "dt": timestamp,
                    "prob": round(float(churn_probability), 4),
                    "label": predicted_label,
                    "version": model_version,
                    "status": retention_status,
                },
            )
            prediction_id = int(res.lastrowid)

            conn.execute(
                text(
                    """
                    INSERT INTO PredictionHistory
                        (PredictionID, CustomerID, ChurnProbability, PredictedLabel, PredictionDateTime, ModelVersion, RetentionStatus)
                    VALUES
                        (:pid, :customer_id, :prob, :label, :dt, :version, :status)
                    """
                ),
                {
                    "pid": prediction_id,
                    "customer_id": customer_id,
                    "prob": round(float(churn_probability), 4),
                    "label": predicted_label,
                    "dt": timestamp,
                    "version": model_version,
                    "status": retention_status,
                },
            )

        return prediction_id

    def update_retention_status(self, prediction_id: int, new_status: str) -> bool:
        """Update retention status on Prediction and log the update to PredictionHistory (FR-2.8)."""
        if new_status not in RETENTION_STATUSES:
            raise ValueError(f"Invalid RetentionStatus '{new_status}'.")

        timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        with self.engine.begin() as conn:
            row = conn.execute(
                text(
                    "SELECT CustomerID, ChurnProbability, PredictedLabel, ModelVersion FROM Prediction WHERE PredictionID = :pid"
                ),
                {"pid": prediction_id},
            ).fetchone()
            if row is None:
                return False

            conn.execute(
                text("UPDATE Prediction SET RetentionStatus = :status WHERE PredictionID = :pid"),
                {"status": new_status, "pid": prediction_id},
            )
            conn.execute(
                text(
                    """
                    INSERT INTO PredictionHistory
                        (PredictionID, CustomerID, ChurnProbability, PredictedLabel, PredictionDateTime, ModelVersion, RetentionStatus)
                    VALUES
                        (:pid, :cid, :prob, :label, :dt, :ver, :status)
                    """
                ),
                {
                    "pid": prediction_id,
                    "cid": row[0],
                    "prob": row[1],
                    "label": row[2],
                    "dt": timestamp,
                    "ver": row[3],
                    "status": new_status,
                },
            )
        return True

    def get_prediction_history(self, limit: int = 100) -> pd.DataFrame:
        """Retrieve recent prediction records ordered newest first."""
        with self.engine.connect() as conn:
            df = pd.read_sql_query(
                text(
                    "SELECT HistoryID, PredictionID, CustomerID, ChurnProbability, PredictedLabel, "
                    "PredictionDateTime, ModelVersion, RetentionStatus "
                    "FROM PredictionHistory ORDER BY HistoryID DESC LIMIT :lim"
                ),
                conn,
                params={"lim": int(limit)},
            )
        return df

    def sync_customers(self, df: pd.DataFrame) -> int:
        """Store customer dataset records into Customer table if empty (FR-1.8)."""
        with self.engine.connect() as conn:
            count = conn.execute(text("SELECT COUNT(*) FROM Customer")).scalar() or 0
        if count == 0 and not df.empty:
            df.to_sql("Customer", self.engine, if_exists="append", index=False)
            return len(df)
        return int(count)
