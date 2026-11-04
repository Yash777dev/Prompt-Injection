"""
Backwards-compatibility shim for app.agent_simulator.
Re-exports from app.agent_firewall.
"""
from app.agent_firewall import (
    AUTHORIZED_ACTIONS,
    AUTHORIZED_RECIPIENTS,
    SENSITIVE_ACTIONS,
    SYNTHETIC_RECORDS,
    ActionPolicy,
    run_agent_simulation,
    tool_draft_email,
    tool_search_local_demo_records,
    tool_send_email_blocked,
    tool_summarize_document,
)

__all__ = [
    "AUTHORIZED_ACTIONS",
    "AUTHORIZED_RECIPIENTS",
    "SENSITIVE_ACTIONS",
    "SYNTHETIC_RECORDS",
    "ActionPolicy",
    "run_agent_simulation",
    "tool_draft_email",
    "tool_search_local_demo_records",
    "tool_send_email_blocked",
    "tool_summarize_document",
]
