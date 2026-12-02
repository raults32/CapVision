"""Pruebas del registro de sesiones (Fase 8). Usa carpetas temporales."""

import csv
import json
from datetime import datetime

import numpy as np
import pytest

from software import inspection_result as ir
from software.session_manager import SessionError, SessionManager

NOW = datetime(2026, 12, 2, 10, 30, 0)
CONFIG = {"model": {"version": "run_x", "threshold": 0.6}, "source": {"camera": 0}}


def result(i, status, **kw):
    if status == ir.APPROVED:
        kw.setdefault("approved", True)
    return ir.InspectionResult(f"INS-{i:06d}", "s", status, inspection_time_ms=400.0 + i,
                               inference_time_ms=6.0, **kw)


def test_crea_carpeta_y_configuracion(tmp_path):
    s = SessionManager(tmp_path, CONFIG, now=NOW)
    assert s.path == tmp_path / "session_20261202_103000" and s.session_id == s.path.name
    data = json.loads((s.path / "session_config.json").read_text(encoding="utf-8"))
    assert data["model"]["threshold"] == 0.6 and data["session_id"] == s.session_id


def test_no_sobrescribe_una_sesion_existente(tmp_path):
    a = SessionManager(tmp_path, CONFIG, now=NOW)
    b = SessionManager(tmp_path, CONFIG, now=NOW)
    assert a.path != b.path and b.path.name == "session_20261202_103000_2"


def test_registro_csv_jsonl_e_idempotencia(tmp_path):
    s = SessionManager(tmp_path, CONFIG, now=NOW)
    r = result(1, ir.APPROVED, predicted_class=1)
    assert s.record(r) is True
    assert s.record(r) is False                       # la misma inspección no se cuenta dos veces
    s.record(result(2, ir.REJECTED, predicted_class=0))
    with (s.path / "inspections.csv").open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert [row["status"] for row in rows] == [ir.APPROVED, ir.REJECTED]
    lines = (s.path / "inspections.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2 and json.loads(lines[0])["inspection_id"] == "INS-000001"


def test_resumen_porcentajes_sobre_decisiones_validas(tmp_path):
    s = SessionManager(tmp_path, CONFIG, now=NOW)
    statuses = [ir.APPROVED] * 3 + [ir.REJECTED] + [ir.REVIEW_REQUIRED, ir.INCOMPLETE]
    for i, st in enumerate(statuses, 1):
        s.record(result(i, st))
    s.record(result(7, ir.ERROR, error_message="fallo simulado"))
    path = s.close({"fps": 30})
    summary = json.loads(path.read_text(encoding="utf-8"))
    assert (summary["approved"], summary["rejected"], summary["review_required"]) == (3, 1, 1)
    assert (summary["incomplete"], summary["errors"], summary["total_inspections"]) == (1, 1, 7)
    assert summary["valid_decisions"] == 4
    assert summary["approval_rate"] == pytest.approx(0.75) and summary["rejection_rate"] == pytest.approx(0.25)
    assert "NO son exactitud" in summary["note"] and summary["threshold"] == 0.6
    assert any("fallo simulado" in e for e in summary["system_errors"])
    assert summary["performance"] == {"fps": 30} and summary["ended"] is not None


def test_sin_decisiones_no_inventa_porcentajes(tmp_path):
    summary = SessionManager(tmp_path, None, now=NOW).summary()      # modo solo presencia: sin modelo
    assert summary["approval_rate"] is None and summary["model_version"] is None
    assert summary["total_inspections"] == 0


def test_evidencia_solo_bajo_demanda(tmp_path):
    s = SessionManager(tmp_path, CONFIG, now=NOW)
    assert not (s.path / "evidence").exists()
    p = s.save_evidence(np.full((20, 20, 3), 128, np.uint8), "INS-000001")
    assert p.exists() and p.parent.name == "evidence"


def test_sesion_deshabilitada_no_escribe(tmp_path):
    s = SessionManager(tmp_path, CONFIG, enabled=False, now=NOW)
    assert s.path is None and s.record(result(1, ir.APPROVED)) and s.counts[ir.APPROVED] == 1
    assert s.save_evidence(np.zeros((5, 5, 3), np.uint8)) is None and s.close() is None
    assert list(tmp_path.iterdir()) == []


def test_ids_consecutivos(tmp_path):
    s = SessionManager(tmp_path, enabled=False)
    assert [s.next_inspection_id() for _ in range(3)] == ["INS-000001", "INS-000002", "INS-000003"]


def test_error_al_crear_la_carpeta(tmp_path):
    blocker = tmp_path / "archivo"
    blocker.write_text("x")
    with pytest.raises(SessionError):
        SessionManager(blocker, CONFIG, now=NOW)      # la base es un archivo, no una carpeta
