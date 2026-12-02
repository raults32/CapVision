"""Pruebas del reporte del dataset (scripts/dataset_report.py)."""

from scripts.dataset_report import build_report, make_charts
from software.dataset_validator import validate_dataset


def test_reporte_de_dataset_vacio_sin_estadisticas_inventadas(manager, tmp_path):
    validation = validate_dataset(manager)
    report = build_report(manager, validation, None)
    assert report["dataset_empty"] is True
    assert report["total_images"] == 0
    assert report["quality"]["brightness"] is None
    assert report["splits"] is None
    assert "vacío" in report["message"]
    assert make_charts(report, validation, tmp_path / "graficas") == []
    assert not (tmp_path / "graficas").exists()


def test_reporte_y_graficas(manager, make_image, tmp_path):
    manager.save_frame(make_image(1), "buenas", "tapa_0001", "lote_01")
    manager.save_frame(make_image(1), "buenas", "tapa_0002", "lote_01")   # duplicado exacto
    manager.save_frame(make_image(3, low=0, high=20), "malas", "tapa_0003", defect_type="grieta")
    validation = validate_dataset(manager)
    report = build_report(manager, validation, None)

    assert report["images_by_label"] == {"buenas": 2, "malas": 1}
    assert report["physical_caps"] == 3
    assert report["duplicates"] == 2
    assert report["lighting_warnings"] == 1
    assert report["resolutions"] == {"320x240": 3}
    paths = make_charts(report, validation, tmp_path / "graficas")
    assert [p.name for p in paths] == ["01_clases.png", "02_conjuntos.png", "03_resoluciones.png", "04_calidad.png"]
    assert all(p.stat().st_size > 0 for p in paths)
