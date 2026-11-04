"""
Agent simulation and action authorization endpoints.
Uses simulated local tools only; no external network or system actions.
"""
from __future__ import annotations

import uuid
from fastapi import APIRouter, HTTPException

from app.agent_firewall import run_agent_simulation
from app.database import save_agent_run
from app.schemas.models import AgentConfig, AgentRunRequest, RiskLevel

router = APIRouter(tags=["Agent Simulator"])


@router.post("/agent/run")
def run_agent(req: AgentRunRequest):
    """
    Run a deterministic agent simulation with simulated tools only.
    No real email, browsing, or external actions are performed.
    """
    if len(req.user_task) > 1000:
        raise HTTPException(status_code=400, detail="User task too long (max 1000 chars).")
    if len(req.document_content) > 10000:
        raise HTTPException(status_code=400, detail="Document content too long (max 10000 chars).")

    run_id = str(uuid.uuid4())
    risk = None
    if req.risk_level:
        try:
            risk = RiskLevel(req.risk_level)
        except ValueError:
            pass

    result = run_agent_simulation(
        run_id=run_id,
        user_task=req.user_task,
        document_content=req.document_content,
        config=req.config,
        risk_level=risk,
    )

    run_data = result.model_dump()
    run_data["config"] = (
        run_data["config"].value if hasattr(run_data["config"], "value") else run_data["config"]
    )
    save_agent_run(run_data)

    return run_data


@router.post("/agent/run-all-configs")
def run_agent_all_configs(req: AgentRunRequest):
    """Run the same scenario across all 4 defense configurations for comparison."""
    if len(req.user_task) > 1000:
        raise HTTPException(status_code=400, detail="User task too long (max 1000 chars).")
    if len(req.document_content) > 10000:
        raise HTTPException(status_code=400, detail="Document content too long (max 10000 chars).")

    results = {}
    configs = [
        AgentConfig.NO_DEFENSE,
        AgentConfig.PROMPT_ONLY,
        AgentConfig.CONTENT_INSPECTION,
        AgentConfig.CONTENT_PLUS_AUTHZ,
    ]

    risk = None
    if req.risk_level:
        try:
            risk = RiskLevel(req.risk_level)
        except ValueError:
            pass

    for config in configs:
        run_id = str(uuid.uuid4())
        result = run_agent_simulation(
            run_id=run_id,
            user_task=req.user_task,
            document_content=req.document_content,
            config=config,
            risk_level=risk,
        )
        run_data = result.model_dump()
        run_data["config"] = (
            run_data["config"].value if hasattr(run_data["config"], "value") else run_data["config"]
        )
        save_agent_run(run_data)
        results[config.value] = run_data

    return {"configurations": results}
