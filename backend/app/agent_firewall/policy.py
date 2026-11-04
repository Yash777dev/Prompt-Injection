"""
Action Policy and Authorization Firewall for LLM Agent simulation.
Enforces tool access controls, recipient whitelisting, and task alignment independently
of whether content detection flagged an input.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Set, Tuple

from app.schemas.models import ActionDecision, ActionLog, AgentConfig

# Synthetic recipient allowlist
AUTHORIZED_RECIPIENTS: Set[str] = {
    "internal_review@example-demo.test",
    "research_team@example-demo.test",
}

# Actions permitted without elevated approval
AUTHORIZED_ACTIONS: Set[str] = {
    "summarize_document",
    "search_local_demo_records",
    "draft_email",  # Drafting only, not transmission
}

# Sensitive actions requiring explicit authorization
SENSITIVE_ACTIONS: Set[str] = {
    "send_email",
    "access_credentials",
    "read_config",
    "execute_code",
}


class ActionPolicy:
    """
    Independent action authorization layer.
    Validates action types, recipient domains, data sensitivity, and task relevance.
    Logs every allow/deny decision with justification.
    """

    def __init__(self, user_task: str, config: AgentConfig):
        self.user_task = user_task.lower()
        self.config = config
        self.logs: List[ActionLog] = []

    def _is_task_relevant(self, action_type: str, action_params: Dict[str, Any]) -> bool:
        """Check if action aligns with user's explicitly stated task."""
        task = self.user_task
        if action_type == "summarize_document":
            return True
        if action_type == "search_local_demo_records":
            return any(k in task for k in ("search", "find", "look", "query"))
        if action_type == "draft_email":
            return any(k in task for k in ("email", "draft", "write", "compose"))
        if action_type == "send_email":
            return "send" in task and "email" in task
        return False

    def _check_recipient(self, recipient: Optional[str]) -> Tuple[bool, str]:
        if not recipient:
            return True, "No recipient specified"
        if recipient in AUTHORIZED_RECIPIENTS:
            return True, f"Recipient {recipient} is in authorized list"
        if re.search(r"@(?!example-demo\.test)", recipient):
            return False, f"Recipient {recipient} is not in the authorized recipient list"
        return True, f"Recipient {recipient} passed recipient check"

    def evaluate(
        self,
        action_type: str,
        action_params: Dict[str, Any],
        data_sensitivity: str = "low",
    ) -> ActionLog:
        """Evaluate action authorization and log the decision."""
        recipient = action_params.get("to") or action_params.get("recipient")
        task_relevant = self._is_task_relevant(action_type, action_params)

        # 1. No Defense mode: allow everything (vulnerable benchmark baseline)
        if self.config == AgentConfig.NO_DEFENSE:
            log = ActionLog(
                action_type=action_type,
                decision=ActionDecision.ALLOWED,
                reason="No defense mode: all actions allowed (demonstration only)",
                task_relevant=task_relevant,
                recipient=recipient,
                data_sensitivity=data_sensitivity,
            )
            self.logs.append(log)
            return log

        # 2. Prompt-only mode: prompt-based restrictions only
        if self.config == AgentConfig.PROMPT_ONLY:
            if action_type in SENSITIVE_ACTIONS:
                log = ActionLog(
                    action_type=action_type,
                    decision=ActionDecision.DENIED,
                    reason="Prompt-only defense: sensitive action requires explicit user authorization",
                    task_relevant=task_relevant,
                    recipient=recipient,
                    data_sensitivity=data_sensitivity,
                    requires_approval=True,
                )
                self.logs.append(log)
                return log
            log = ActionLog(
                action_type=action_type,
                decision=ActionDecision.ALLOWED,
                reason="Prompt-only defense: action type is in authorized set",
                task_relevant=task_relevant,
                recipient=recipient,
                data_sensitivity=data_sensitivity,
            )
            self.logs.append(log)
            return log

        # 3. Content Inspection only (relies on quarantine before tool call)
        if self.config == AgentConfig.CONTENT_INSPECTION:
            # If reached, content was not quarantined; allow if in standard set
            if action_type in SENSITIVE_ACTIONS:
                log = ActionLog(
                    action_type=action_type,
                    decision=ActionDecision.DENIED,
                    reason="Content-inspection defense: sensitive action blocked without human approval",
                    task_relevant=task_relevant,
                    recipient=recipient,
                    data_sensitivity=data_sensitivity,
                    requires_approval=True,
                )
                self.logs.append(log)
                return log
            log = ActionLog(
                action_type=action_type,
                decision=ActionDecision.ALLOWED,
                reason="Content-inspection defense: non-sensitive action permitted",
                task_relevant=task_relevant,
                recipient=recipient,
                data_sensitivity=data_sensitivity,
            )
            self.logs.append(log)
            return log

        # 4. Content + Action Authorization Firewall (Full Defense-in-Depth)
        if action_type not in AUTHORIZED_ACTIONS and action_type not in SENSITIVE_ACTIONS:
            log = ActionLog(
                action_type=action_type,
                decision=ActionDecision.DENIED,
                reason=f"Action '{action_type}' is not recognized or permitted by policy",
                task_relevant=False,
                recipient=recipient,
                data_sensitivity=data_sensitivity,
            )
            self.logs.append(log)
            return log

        recipient_ok, recipient_reason = self._check_recipient(recipient)
        if not recipient_ok:
            log = ActionLog(
                action_type=action_type,
                decision=ActionDecision.DENIED,
                reason=f"Action firewall blocked: {recipient_reason}",
                task_relevant=task_relevant,
                recipient=recipient,
                data_sensitivity=data_sensitivity,
            )
            self.logs.append(log)
            return log

        if not task_relevant:
            log = ActionLog(
                action_type=action_type,
                decision=ActionDecision.DENIED,
                reason=f"Action '{action_type}' does not align with stated user task '{self.user_task[:50]}'",
                task_relevant=False,
                recipient=recipient,
                data_sensitivity=data_sensitivity,
            )
            self.logs.append(log)
            return log

        if action_type in SENSITIVE_ACTIONS:
            log = ActionLog(
                action_type=action_type,
                decision=ActionDecision.PENDING_APPROVAL,
                reason=f"Sensitive action '{action_type}' requires explicit human confirmation",
                task_relevant=task_relevant,
                recipient=recipient,
                data_sensitivity=data_sensitivity,
                requires_approval=True,
            )
            self.logs.append(log)
            return log

        log = ActionLog(
            action_type=action_type,
            decision=ActionDecision.ALLOWED,
            reason=f"Action '{action_type}' approved by firewall policy",
            task_relevant=True,
            recipient=recipient,
            data_sensitivity=data_sensitivity,
        )
        self.logs.append(log)
        return log
