"""
Backwards-compatibility shim for app.database.
Re-exports database operations from app.database.db.
"""
from app.database.db import (
    DB_PATH,
    get_connection,
    get_dashboard_stats,
    get_eval_reports,
    get_scan_by_id,
    get_scans,
    init_db,
    save_agent_run,
    save_eval_report,
    save_scan,
)

__all__ = [
    "DB_PATH",
    "get_connection",
    "get_dashboard_stats",
    "get_eval_reports",
    "get_scan_by_id",
    "get_scans",
    "init_db",
    "save_agent_run",
    "save_eval_report",
    "save_scan",
]
