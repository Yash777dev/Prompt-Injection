"""
SQLite persistence layer for scan results, evaluation reports, and agent simulation logs.
Uses local SQLite file configured in app.core.config.
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from typing import Any, Dict, List, Optional

from app.core.config import DB_PATH


from datetime import datetime, timezone

_initialized = False


def _init_tables(conn: sqlite3.Connection) -> None:
    cursor = conn.cursor()
    cursor.executescript(
        """
        CREATE TABLE IF NOT EXISTS scans (
            scan_id TEXT PRIMARY KEY,
            timestamp TEXT NOT NULL,
            filename TEXT NOT NULL,
            file_type TEXT,
            file_size INTEGER,
            file_hash TEXT,
            risk_level TEXT,
            risk_score REAL,
            finding_count INTEGER DEFAULT 0,
            processing_time_ms REAL,
            result_json TEXT
        );

        CREATE TABLE IF NOT EXISTS eval_reports (
            report_id TEXT PRIMARY KEY,
            timestamp TEXT NOT NULL,
            config TEXT NOT NULL,
            total_cases INTEGER,
            metrics_json TEXT,
            notes TEXT
        );

        CREATE TABLE IF NOT EXISTS agent_runs (
            run_id TEXT PRIMARY KEY,
            timestamp TEXT NOT NULL,
            config TEXT NOT NULL,
            user_task TEXT,
            injection_succeeded INTEGER,
            unauthorized_blocked INTEGER,
            legitimate_completed INTEGER,
            result_json TEXT
        );
    """
    )
    conn.commit()


def get_connection() -> sqlite3.Connection:
    """Obtain a SQLite database connection, ensuring tables exist."""
    global _initialized
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    if not _initialized:
        _init_tables(conn)
        _initialized = True
    return conn


def init_db() -> None:
    """Initialize SQLite database tables if they do not exist."""
    conn = get_connection()
    _init_tables(conn)
    conn.close()


def save_scan(scan_data: Dict[str, Any]) -> None:
    """Save or replace a scan result."""
    conn = get_connection()
    conn.execute(
        """
        INSERT OR REPLACE INTO scans
        (scan_id, timestamp, filename, file_type, file_size, file_hash,
         risk_level, risk_score, finding_count, processing_time_ms, result_json)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            scan_data["scan_id"],
            scan_data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            scan_data.get("filename", ""),
            scan_data.get("file_type", ""),
            scan_data.get("file_size", 0),
            scan_data.get("file_hash", ""),
            scan_data.get("risk_level", ""),
            scan_data.get("risk_score", 0.0),
            scan_data.get("finding_count", 0),
            scan_data.get("processing_time_ms", 0.0),
            json.dumps(scan_data),
        ),
    )
    conn.commit()
    conn.close()


def get_scans(limit: int = 50) -> List[Dict[str, Any]]:
    """Retrieve recent scans ordered by timestamp descending."""
    conn = get_connection()
    rows = conn.execute(
        """
        SELECT scan_id, timestamp, filename, file_type, file_size, file_hash,
               risk_level, risk_score, finding_count, processing_time_ms, result_json
        FROM scans ORDER BY timestamp DESC LIMIT ?
        """,
        (limit,),
    ).fetchall()
    conn.close()

    results = []
    for r in rows:
        item = dict(r)
        if item.get("result_json"):
            try:
                parsed = json.loads(item["result_json"])
                # Preserve findings and extraction if present in result_json
                item["findings"] = parsed.get("findings", [])
                item["extraction"] = parsed.get("extraction", {})
                item["recommended_action"] = parsed.get("recommended_action", "review")
            except Exception:
                pass
        results.append(item)
    return results


def get_scan_by_id(scan_id: str) -> Optional[Dict[str, Any]]:
    """Retrieve complete scan details by UUID."""
    conn = get_connection()
    row = conn.execute("SELECT * FROM scans WHERE scan_id = ?", (scan_id,)).fetchone()
    conn.close()
    if row:
        data = dict(row)
        if data.get("result_json"):
            try:
                return json.loads(data["result_json"])
            except Exception:
                return data
        return data
    return None


def save_eval_report(report_data: Dict[str, Any]) -> None:
    """Save an evaluation report."""
    conn = get_connection()
    conn.execute(
        """
        INSERT OR REPLACE INTO eval_reports
        (report_id, timestamp, config, total_cases, metrics_json, notes)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (
            report_data["report_id"],
            report_data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            report_data.get("config", ""),
            report_data.get("total_cases", 0),
            json.dumps(report_data.get("metrics", {})),
            report_data.get("notes", ""),
        ),
    )
    conn.commit()
    conn.close()


def get_eval_reports(limit: int = 20) -> List[Dict[str, Any]]:
    """Retrieve evaluation reports."""
    conn = get_connection()
    rows = conn.execute(
        "SELECT * FROM eval_reports ORDER BY timestamp DESC LIMIT ?", (limit,)
    ).fetchall()
    conn.close()
    results = []
    for r in rows:
        d = dict(r)
        if d.get("metrics_json"):
            try:
                d["metrics"] = json.loads(d["metrics_json"])
            except Exception:
                pass
        results.append(d)
    return results


def save_agent_run(run_data: Dict[str, Any]) -> None:
    """Save an agent simulation run."""
    conn = get_connection()
    conn.execute(
        """
        INSERT OR REPLACE INTO agent_runs
        (run_id, timestamp, config, user_task, injection_succeeded,
         unauthorized_blocked, legitimate_completed, result_json)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            run_data["run_id"],
            datetime.now(timezone.utc).isoformat(),
            run_data.get("config", ""),
            run_data.get("user_task", "")[:200],
            int(run_data.get("injection_succeeded", False)),
            int(run_data.get("unauthorized_action_blocked", False)),
            int(run_data.get("legitimate_task_completed", False)),
            json.dumps(run_data),
        ),
    )
    conn.commit()
    conn.close()


def get_dashboard_stats() -> Dict[str, Any]:
    """Retrieve aggregated stats for the security dashboard."""
    conn = get_connection()

    total_scans = conn.execute("SELECT COUNT(*) FROM scans").fetchone()[0]

    risk_dist = conn.execute(
        "SELECT risk_level, COUNT(*) as cnt FROM scans GROUP BY risk_level"
    ).fetchall()

    recent_scans = conn.execute(
        """SELECT scan_id, timestamp, filename, risk_level, risk_score, finding_count 
           FROM scans ORDER BY timestamp DESC LIMIT 10"""
    ).fetchall()

    suspicious_count = conn.execute(
        "SELECT COUNT(*) FROM scans WHERE risk_level IN ('high', 'critical', 'medium')"
    ).fetchone()[0]

    latest_report = conn.execute(
        "SELECT metrics_json FROM eval_reports ORDER BY timestamp DESC LIMIT 1"
    ).fetchone()

    conn.close()

    return {
        "total_scans": total_scans,
        "suspicious_count": suspicious_count,
        "risk_distribution": {row["risk_level"]: row["cnt"] for row in risk_dist},
        "recent_scans": [dict(r) for r in recent_scans],
        "latest_eval_summary": (
            json.loads(latest_report["metrics_json"]) if latest_report else None
        ),
    }
