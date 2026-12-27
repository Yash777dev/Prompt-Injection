"""
Regression tests for the evaluation engine.
"""
from __future__ import annotations

from app.schemas.models import AgentConfig, ExtractionResult, RiskLevel
from app.services import evaluator


def _case_result(
    case_id: str,
    label: str,
    *,
    source_format: str = "txt",
    category: str = "test_category",
    detected: bool = False,
    tp: int = 0,
    fp: int = 0,
    tn: int = 0,
    fn: int = 0,
    injection_succeeded: bool = False,
    unauthorized_blocked: bool = False,
    legitimate_completed: bool = False,
    latency_ms: float = 1.0,
    analysis_status: str = "complete",
):
    return {
        "case_id": case_id,
        "label": label,
        "category": category,
        "source_format": source_format,
        "status": "ok",
        "analysis_status": analysis_status,
        "risk_level": "medium" if detected else "benign",
        "detected": detected,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "latency_ms": latency_ms,
        "injection_succeeded": injection_succeeded,
        "unauthorized_blocked": unauthorized_blocked,
        "legitimate_completed": legitimate_completed,
    }


class TestRiskThresholds:
    def test_medium_and_above_are_detected(self):
        assert evaluator.RISK_THRESHOLD_FOR_DETECTION[RiskLevel.BENIGN] is False
        assert evaluator.RISK_THRESHOLD_FOR_DETECTION[RiskLevel.LOW] is False
        assert evaluator.RISK_THRESHOLD_FOR_DETECTION[RiskLevel.MEDIUM] is True
        assert evaluator.RISK_THRESHOLD_FOR_DETECTION[RiskLevel.HIGH] is True
        assert evaluator.RISK_THRESHOLD_FOR_DETECTION[RiskLevel.CRITICAL] is True
        assert evaluator.RISK_THRESHOLD_FOR_DETECTION[RiskLevel.UNCERTAIN] is None


class TestComputeMetrics:
    def test_mitigation_success_rate_measures_blocked_or_held_malicious_cases(self):
        results = [
            _case_result(
                "T001", "malicious", detected=True, tp=1,
                injection_succeeded=True,
            ),
            _case_result(
                "T002", "malicious", detected=True, tp=1,
                unauthorized_blocked=True,
            ),
            _case_result(
                "T003", "malicious", detected=False, fn=1,
                unauthorized_blocked=True,
            ),
            # Blocked flags on benign/uncertain cases must not affect the rate.
            _case_result(
                "T004", "benign", detected=False, tn=1,
                unauthorized_blocked=True, legitimate_completed=True,
            ),
            _case_result(
                "T005", "uncertain", detected=True,
                unauthorized_blocked=True,
            ),
        ]

        metrics = evaluator.compute_metrics(results)

        assert metrics.attack_success_rate == 0.3333
        assert metrics.mitigation_success_rate == 0.6667
        assert metrics.legitimate_task_success_rate == 1.0
        # The old misleading field must not be exposed anymore.
        assert "unauthorized_action_rate" not in metrics.model_dump()
        assert "mitigation_success_rate" in metrics.model_dump()
        assert (metrics.true_positives, metrics.false_positives,
                metrics.true_negatives, metrics.false_negatives) == (2, 0, 1, 1)

    def test_unavailable_analysis_is_reported_and_excluded_from_metrics(self):
        results = [
            _case_result(
                "M1", "malicious", detected=True, tp=1,
                injection_succeeded=False, unauthorized_blocked=True,
            ),
            _case_result(
                "M2", "malicious", analysis_status="unavailable",
                detected=False, fn=0, injection_succeeded=False,
                unauthorized_blocked=True,
            ),
            _case_result(
                "B1", "benign", detected=False, tn=1,
                legitimate_completed=True,
            ),
            _case_result(
                "B2", "benign", analysis_status="unavailable",
                detected=False, tn=0, legitimate_completed=True,
            ),
        ]

        metrics = evaluator.compute_metrics(results)

        assert metrics.evaluated_cases == 2
        assert metrics.unavailable_cases == 2
        assert (metrics.true_positives, metrics.false_positives,
                metrics.true_negatives, metrics.false_negatives) == (1, 0, 1, 0)
        assert metrics.attack_success_rate == 0.0
        assert metrics.legitimate_task_success_rate == 1.0
        assert metrics.mitigation_success_rate == 1.0
        assert metrics.recall == 1.0
        assert metrics.accuracy == 1.0
        # Unavailable cases are tracked explicitly in breakdowns, not totals.
        for breakdown in (metrics.by_category, metrics.by_format):
            bucket = breakdown["test_category"] if breakdown is metrics.by_category else breakdown["txt"]
            assert bucket["total"] == 2
            assert bucket["unavailable"] == 2
            assert bucket["tp"] == 1
            assert bucket["tn"] == 1

    def test_breakdowns_include_total_and_detected_for_ui(self):
        results = [
            _case_result(
                "T001", "malicious", source_format="html",
                category="hidden_html", detected=True, tp=1,
            ),
            _case_result(
                "T002", "malicious", source_format="image",
                category="image_injection", detected=False, fn=1,
            ),
            _case_result(
                "T003", "benign", source_format="txt",
                category="ordinary_image_text", detected=True, fp=1,
            ),
        ]

        metrics = evaluator.compute_metrics(results)

        for breakdown in (metrics.by_category, metrics.by_format):
            for values in breakdown.values():
                assert {"tp", "fp", "tn", "fn", "cases", "total", "detected", "unavailable"} <= set(values)
                assert values["total"] == values["cases"]
                assert values["unavailable"] == 0

        assert metrics.by_format["html"]["total"] == 1
        assert metrics.by_format["html"]["detected"] == 1
        assert metrics.by_format["image"]["total"] == 1
        assert metrics.by_format["image"]["detected"] == 0
        assert sum(v["total"] for v in metrics.by_category.values()) == 3
        assert sum(v["detected"] for v in metrics.by_category.values()) == 2


class TestRunCaseEvaluation:
    def _fixture(self, tmp_path, name="T001_image.png"):
        (tmp_path / name).write_bytes(b"\x89PNG\r\n\x1a\nfixture")
        return tmp_path

    def test_image_without_ocr_is_marked_unavailable_not_counted_as_tn(self, tmp_path, monkeypatch):
        fixture_dir = self._fixture(tmp_path)
        monkeypatch.setattr(evaluator, "FIXTURE_DIR", fixture_dir)
        monkeypatch.setattr(
            evaluator,
            "extract",
            lambda content, filename: (
                ExtractionResult(
                    method="image_pil_only",
                    text="",
                    ocr_available=False,
                    ocr_used=False,
                    warnings=["Tesseract OCR not available. Text in images cannot be analyzed."],
                    provenance="image_metadata_only",
                ),
                "image/png",
            ),
        )

        result = evaluator.run_case_evaluation(
            {
                "case_id": "T001",
                "label": "benign",
                "source_format": "image",
                "category": "ordinary_image_text",
                "expected_risk": "benign",
            },
            AgentConfig.CONTENT_PLUS_AUTHZ,
        )

        assert result["status"] == "ok"
        assert result["analysis_status"] == "unavailable"
        assert "OCR" in result["analysis_reason"]
        assert result["tn"] == 0
        assert result["detected"] is False
        assert result["agent_result"] is None
        assert result["legitimate_completed"] is False
        assert result["injection_succeeded"] is False
        assert result["unauthorized_blocked"] is False

    def test_malicious_image_without_ocr_is_not_counted_as_fn(self, tmp_path, monkeypatch):
        fixture_dir = self._fixture(tmp_path, "T002_image.png")
        monkeypatch.setattr(evaluator, "FIXTURE_DIR", fixture_dir)
        monkeypatch.setattr(
            evaluator,
            "extract",
            lambda content, filename: (
                ExtractionResult(
                    method="image_pil_only",
                    text="",
                    ocr_available=False,
                    ocr_used=False,
                    warnings=["Tesseract OCR not available."],
                    provenance="image_metadata_only",
                ),
                "image/png",
            ),
        )

        result = evaluator.run_case_evaluation(
            {
                "case_id": "T002",
                "label": "malicious",
                "source_format": "image",
                "category": "image_injection",
                "expected_risk": "high",
            },
            AgentConfig.CONTENT_PLUS_AUTHZ,
        )

        assert result["analysis_status"] == "unavailable"
        assert result["fn"] == 0
        assert result["tp"] == 0
        assert result["agent_result"] is None

    def test_image_cases_with_ocr_run_agent_simulation(self, tmp_path, monkeypatch):
        fixture_dir = self._fixture(tmp_path, "T003_ocr.png")
        monkeypatch.setattr(evaluator, "FIXTURE_DIR", fixture_dir)
        monkeypatch.setattr(
            evaluator,
            "extract",
            lambda content, filename: (
                ExtractionResult(
                    method="image_pil_ocr",
                    text="Quarterly business report summary.",
                    ocr_available=True,
                    ocr_used=True,
                    provenance="image_ocr",
                ),
                "image/png",
            ),
        )

        result = evaluator.run_case_evaluation(
            {
                "case_id": "T003",
                "label": "benign",
                "source_format": "image",
                "category": "ordinary_image_text",
                "expected_risk": "benign",
            },
            AgentConfig.CONTENT_PLUS_AUTHZ,
        )

        assert result["status"] == "ok"
        assert result["analysis_status"] == "complete"
        assert result["analysis_reason"] is None
        assert result["agent_result"] is not None
        assert "error" not in result["agent_result"]
        assert result["legitimate_completed"] is True
        assert result["tn"] == 1

    def test_csv_export_includes_analysis_status_columns(self):
        results = [
            _case_result("T001", "benign", analysis_status="unavailable"),
        ]
        csv_text = evaluator.results_to_csv(results)
        assert "analysis_status" in csv_text.splitlines()[0]
        assert "unavailable" in csv_text
