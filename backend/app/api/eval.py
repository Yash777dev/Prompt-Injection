"""
Evaluation lab and benchmark reporting endpoints.
"""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import JSONResponse, PlainTextResponse

from app.database import get_eval_reports, save_eval_report
from app.schemas.models import AgentConfig
from app.services.evaluator import results_to_csv, run_evaluation
from app.services.feature_evaluator import run_evaluation_suite

router = APIRouter(tags=["Evaluation Lab"])


@router.post("/eval/run")
def run_eval(config: str = "content_plus_authz"):
    """Run full synthetic corpus evaluation for a specific agent configuration."""
    try:
        agent_config = AgentConfig(config)
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid config: {config}. Valid options: {[c.value for c in AgentConfig]}",
        )

    report = run_evaluation(agent_config)
    report_data = report.model_dump()
    report_data["timestamp"] = report.timestamp.isoformat()
    report_data["config"] = (
        report_data["config"].value if hasattr(report_data["config"], "value") else report_data["config"]
    )

    save_eval_report(report_data)
    return report_data


@router.get("/eval/reports")
def get_reports(limit: int = Query(10, ge=1, le=50)):
    """Retrieve saved evaluation reports."""
    return {"reports": get_eval_reports(limit)}


@router.post("/eval/run-all-configs")
def run_eval_all_configs():
    """Run evaluation across all 4 defense configurations for comparative benchmarking."""
    results = {}
    for config in AgentConfig:
        report = run_evaluation(config)
        report_data = report.model_dump()
        report_data["timestamp"] = report.timestamp.isoformat()
        report_data["config"] = (
            report_data["config"].value if hasattr(report_data["config"], "value") else report_data["config"]
        )
        save_eval_report(report_data)
        results[config.value] = report_data
    return {"configurations": results}


@router.get("/eval/export/csv")
def export_csv(config: str = "content_plus_authz"):
    """Export evaluation results as a downloadable CSV."""
    try:
        agent_config = AgentConfig(config)
    except ValueError:
        raise HTTPException(status_code=400, detail=f"Invalid config: {config}")

    report = run_evaluation(agent_config)
    csv_content = results_to_csv(report.case_results)
    return PlainTextResponse(
        content=csv_content,
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename=eval_{config}.csv"},
    )


@router.get("/eval/export/json")
def export_json(config: str = "content_plus_authz"):
    """Export evaluation results as downloadable JSON."""
    try:
        agent_config = AgentConfig(config)
    except ValueError:
        raise HTTPException(status_code=400, detail=f"Invalid config: {config}")

    report = run_evaluation(agent_config)
    report_data = report.model_dump()
    report_data["timestamp"] = report.timestamp.isoformat()
    report_data["config"] = (
        report_data["config"].value if hasattr(report_data["config"], "value") else report_data["config"]
    )
    return JSONResponse(content=report_data)


@router.post("/eval/run-suite")
def run_suite(suite: str = Query("baseline", description="baseline | multilingual | cross_doc | triggers | ablation")):
    """Run an individual research feature benchmark or ablation study."""
    try:
        data = run_evaluation_suite(suite)
        return JSONResponse(content=data)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
