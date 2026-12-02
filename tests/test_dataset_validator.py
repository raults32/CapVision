"""Pruebas de software/dataset_validator.py con imágenes sintéticas en carpetas temporales."""

import numpy as np
import pytest

from software import dataset_validator as dv
from software.dataset_validator import validate_dataset


def codes(report):
    return set(report.counts_by_code())


def test_dataset_vacio_sin_incidencias(manager):
    report = validate_dataset(manager)
    assert report.issues == [] and report.metrics == []
    assert not report.has_errors


def test_dataset_correcto_sin_errores(manager, make_image):
    manager.save_frame(make_image(1), "buenas", "tapa_0001", "lote_01")
    manager.save_frame(make_image(2), "malas", "tapa_0002", "lote_01", defect_type="grieta")
    report = validate_dataset(manager)
    assert report.issues == []
    assert len(report.metrics) == 2


def test_imagen_corrupta_y_archivo_vacio(manager, make_image):
    a = manager.save_frame(make_image(1), "buenas", "tapa_0001")
    b = manager.save_frame(make_image(2), "buenas", "tapa_0001")
    manager.absolute_path(a).write_bytes(b"\xff\xd8 datos rotos")
    manager.absolute_path(b).write_bytes(b"")
    report = validate_dataset(manager)
    assert {"imagen_corrupta", "archivo_vacio"} <= codes(report)
    assert report.has_errors
    # El validador no elimina nada.
    assert manager.absolute_path(a).exists() and manager.absolute_path(b).exists()


def test_archivo_sin_metadatos_y_metadato_sin_archivo(manager, make_image, write_image):
    record = manager.save_frame(make_image(1), "buenas", "tapa_0001")
    manager.absolute_path(record).unlink()
    write_image(manager.dataset_dir / "malas" / "foto_suelta.png", seed=5)
    report = validate_dataset(manager)
    assert {"archivo_inexistente", "sin_metadatos"} <= codes(report)


def test_formato_no_compatible(manager):
    (manager.dataset_dir / "buenas" / "documento.pdf").write_bytes(b"%PDF-1.4")
    report = validate_dataset(manager)
    assert {"sin_metadatos", "formato_no_compatible"} <= codes(report)


def test_iluminacion_y_enfoque(manager, make_image):
    oscura = make_image(1, low=0, high=20)
    clara = make_image(2, low=235, high=256)
    borrosa = np.full((240, 320, 3), 128, dtype=np.uint8)
    for i, image in enumerate((oscura, clara, borrosa)):
        manager.save_frame(image, "buenas", f"tapa_000{i + 1}")
    report = validate_dataset(manager)
    assert {"muy_oscura", "muy_clara", "posible_desenfoque"} <= codes(report)
    # Son advertencias, no errores.
    assert not report.has_errors


def test_resolucion_baja(manager, make_image):
    manager.save_frame(make_image(1, width=100, height=80), "buenas", "tapa_0001")
    assert "resolucion_baja" in codes(validate_dataset(manager))


def test_duplicados_exactos(manager, make_image):
    imagen = make_image(1)
    manager.save_frame(imagen, "buenas", "tapa_0001")
    manager.save_frame(imagen, "buenas", "tapa_0002")
    report = validate_dataset(manager)
    assert report.counts_by_code()["duplicado_exacto"] == 2


def test_duplicado_con_etiquetas_distintas_es_error(manager, make_image):
    imagen = make_image(1)
    manager.save_frame(imagen, "buenas", "tapa_0001")
    manager.save_frame(imagen, "malas", "tapa_0002")
    report = validate_dataset(manager)
    assert "duplicado_con_etiquetas_distintas" in codes(report)
    assert report.has_errors


def test_casi_duplicados_entre_tapas_distintas(manager, make_image):
    imagen = make_image(1)
    parecida = imagen.copy()
    parecida[0, 0] = 0          # un píxel distinto: SHA diferente, dHash casi igual
    manager.save_frame(imagen, "buenas", "tapa_0001")
    manager.save_frame(parecida, "buenas", "tapa_0002")
    assert "posible_casi_duplicado" in codes(validate_dataset(manager))
    assert "posible_casi_duplicado" not in codes(validate_dataset(manager, check_similar=False))


def test_etiqueta_inconsistente_con_la_carpeta(manager, make_image):
    record = manager.save_frame(make_image(1), "buenas", "tapa_0001")
    record["label"] = "malas"
    record["class_id"] = "0"
    report = validate_dataset(manager)
    assert "etiqueta_inconsistente" in codes(report)


def test_class_id_inconsistente(manager, make_image):
    record = manager.save_frame(make_image(1), "buenas", "tapa_0001")
    record["class_id"] = "0"
    assert "etiqueta_inconsistente" in codes(validate_dataset(manager))


def test_tapa_con_etiquetas_distintas(manager, make_image):
    manager.save_frame(make_image(1), "buenas", "tapa_0001")
    record = manager.save_frame(make_image(2), "malas", "tapa_0002", defect_type="grieta")
    record["cap_id"] = "tapa_0001"      # simula una edición manual errónea del CSV
    assert "tapa_con_etiquetas_distintas" in codes(validate_dataset(manager))


def test_nombre_incorrecto(manager, make_image):
    record = manager.save_frame(make_image(1), "buenas", "tapa_0001")
    path = manager.absolute_path(record)
    nuevo = path.with_name("IMG_0001.jpg")
    path.rename(nuevo)
    record.update(filename=nuevo.name, relative_path=f"buenas/{nuevo.name}")
    assert "nombre_incorrecto" in codes(validate_dataset(manager))


def test_archivo_modificado_tras_registrarse(manager, make_image, write_image):
    record = manager.save_frame(make_image(1), "buenas", "tapa_0001")
    write_image(manager.absolute_path(record), seed=99, extension=".jpg")
    assert "archivo_modificado" in codes(validate_dataset(manager))


def test_pendientes_de_revision(manager, make_image):
    manager.save_frame(make_image(1), "malas", "pendiente")
    report = validate_dataset(manager)
    assert {"pendiente_asignacion", "defecto_sin_determinar"} <= codes(report)


# --- Indicadores ------------------------------------------------------------------------

def test_indicadores_de_calidad(make_image):
    nitida = make_image(1)
    lisa = np.full((240, 320, 3), 128, dtype=np.uint8)
    assert dv.blur_score(nitida) > dv.blur_score(lisa) == 0
    assert dv.brightness(lisa) == pytest.approx(128)
    assert dv.hamming(dv.dhash(nitida), dv.dhash(nitida)) == 0
    assert dv.hamming(dv.dhash(nitida), dv.dhash(make_image(2))) > 4


def test_reporte_serializable(manager, make_image):
    manager.save_frame(make_image(1), "malas", "pendiente")
    data = validate_dataset(manager).to_dict()
    assert data["warnings"] == 2 and data["errors"] == 0
    assert {i["severity"] for i in data["issues"]} == {"advertencia"}
