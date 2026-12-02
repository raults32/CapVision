"""Pruebas de software/dataset_manager.py (carpetas temporales, sin cámara)."""

from datetime import datetime

import pytest

from software import config
from software import dataset_manager as dm
from software.dataset_manager import DatasetError, DatasetManager, sha256_file


# --- Estructura y mapeo ---------------------------------------------------------

def test_crear_manager_no_crea_nada(tmp_path):
    DatasetManager(tmp_path / "nuevo")
    assert not (tmp_path / "nuevo").exists()


def test_ensure_structure_crea_carpetas(tmp_path):
    manager = DatasetManager(tmp_path / "dataset")
    assert len(manager.missing_dirs()) == 4
    manager.ensure_structure()
    assert manager.missing_dirs() == []
    for name in ("buenas", "malas", "metadata", "splits"):
        assert (tmp_path / "dataset" / name).is_dir()


def test_error_al_crear_carpetas(tmp_path):
    archivo = tmp_path / "dataset"
    archivo.write_text("no es carpeta")
    with pytest.raises(DatasetError):
        DatasetManager(archivo).ensure_structure()


def test_mapeo_de_clases_explicito_y_no_alfabetico():
    assert config.CLASS_MAPPING == {"buenas": 1, "malas": 0}
    alfabetico = {name: i for i, name in enumerate(sorted(config.CLASS_MAPPING))}
    assert alfabetico != config.CLASS_MAPPING      # el orden alfabético daría buenas = 0
    assert config.CLASS_DIRS["buenas"].name == "buenas"


# --- Guardado de capturas ------------------------------------------------------------

def test_captura_buena_en_carpeta_correcta(manager, make_image):
    record = manager.save_frame(make_image(1), "buenas", "tapa_0001", "lote_01", roi=(10, 20, 100, 100))
    path = manager.absolute_path(record)
    assert path.parent == manager.dataset_dir / "buenas"
    assert path.is_file()
    assert record["class_id"] == "1"
    assert record["defect_type"] == "no_aplica"
    assert record["source"] == dm.SOURCE_CAMERA
    assert record["roi"] == "10,20,100,100"
    assert (record["width"], record["height"]) == ("320", "240")
    assert record["relative_path"] == f"buenas/{record['filename']}"
    assert record["sha256"] == sha256_file(path)


def test_captura_mala_clase_cero(manager, make_image):
    record = manager.save_frame(make_image(2), "malas", "tapa_0002", defect_type="grieta")
    assert manager.absolute_path(record).parent.name == "malas"
    assert record["class_id"] == "0"
    assert record["defect_type"] == "grieta"


def test_nombres_unicos_en_el_mismo_segundo(manager, make_image):
    now = datetime(2026, 12, 1, 22, 15, 0)
    a = manager.save_frame(make_image(1), "buenas", "tapa_0001", now=now)
    b = manager.save_frame(make_image(1), "buenas", "tapa_0001", now=now)
    assert a["filename"] != b["filename"]
    assert a["image_id"] != b["image_id"]
    for record in (a, b):
        assert dm.FILENAME_PATTERN.match(record["filename"])
        assert record["filename"].startswith("buenas_20261201_221500_")


def test_una_tapa_no_puede_ser_buena_y_mala(manager, make_image):
    manager.save_frame(make_image(1), "buenas", "tapa_0001")
    with pytest.raises(DatasetError, match="ya está registrada"):
        manager.save_frame(make_image(2), "malas", "tapa_0001")
    assert manager.stats()["total_images"] == 1


def test_siguiente_cap_id(manager, make_image):
    assert manager.next_cap_id() == "tapa_0001"
    manager.save_frame(make_image(1), "buenas", "tapa_0001")
    manager.save_frame(make_image(2), "malas", "tapa_0007")
    assert manager.next_cap_id() == "tapa_0008"


@pytest.mark.parametrize("kwargs", [
    {"label": "regulares"},
    {"cap_id": "tapa 1"},
    {"cap_id": "../fuera"},
    {"defect_type": "mancha"},
])
def test_parametros_invalidos(manager, make_image, kwargs):
    args = {"frame": make_image(1), "label": "buenas", "cap_id": "tapa_0001", **kwargs}
    with pytest.raises(ValueError):
        manager.save_frame(**args)


# --- Metadatos ---------------------------------------------------------------------------

def test_metadatos_persisten_y_se_recargan(manager, make_image):
    record = manager.save_frame(make_image(1), "buenas", "tapa_0001", notes="nota con ñ y acentos")
    nuevo = DatasetManager(manager.dataset_dir)
    assert nuevo.records == [record]
    header = manager.metadata_csv.read_text(encoding="utf-8-sig").splitlines()[0]
    for column in ("image_id", "cap_id", "lot_id", "filename", "relative_path", "label", "class_id", "width",
                   "height", "capture_date", "source", "sha256", "defect_type", "notes"):
        assert column in header.split(",")


def test_guardado_atomico_no_deja_temporales(manager, make_image):
    for seed in range(3):
        manager.save_frame(make_image(seed), "buenas", "tapa_0001")
    assert [p.name for p in manager.metadata_dir.iterdir()] == ["images.csv"]


def test_metadatos_con_columnas_faltantes(manager):
    manager.metadata_csv.write_text("foo,bar\n1,2\n", encoding="utf-8")
    with pytest.raises(DatasetError, match="columnas"):
        DatasetManager(manager.dataset_dir).records


def test_error_de_escritura_de_metadatos_revierte_la_imagen(manager, make_image, monkeypatch):
    def falla(*args, **kwargs):
        raise PermissionError("bloqueado")

    monkeypatch.setattr(dm, "write_bytes_atomic", falla)
    with pytest.raises(DatasetError, match="metadatos"):
        manager.save_frame(make_image(1), "buenas", "tapa_0001")
    assert manager.records == []
    assert list((manager.dataset_dir / "buenas").iterdir()) == []


def test_error_al_escribir_imagen(manager, make_image, monkeypatch):
    def falla(*args, **kwargs):
        raise OSError("disco lleno")

    monkeypatch.setattr("builtins.open", falla)
    with pytest.raises(DatasetError, match="No se pudo guardar la imagen"):
        manager.save_frame(make_image(1), "buenas", "tapa_0001")
    monkeypatch.undo()
    assert manager.records == []


# --- Importación --------------------------------------------------------------------------

@pytest.fixture
def carpeta_origen(tmp_path, write_image):
    src = tmp_path / "fotos"
    write_image(src / "a.png", seed=1)
    write_image(src / "b.JPG", seed=2, extension=".jpg")
    (src / "a_copia.png").write_bytes((src / "a.png").read_bytes())   # duplicado exacto
    (src / "rota.jpg").write_bytes(b"esto no es una imagen")
    (src / "vacia.png").write_bytes(b"")
    (src / "notas.txt").write_text("texto")
    write_image(src / "sub" / "c.webp", seed=3)
    return src


def test_importar_carpeta(manager, carpeta_origen):
    originales = {p: p.read_bytes() for p in carpeta_origen.rglob("*") if p.is_file()}
    summary = manager.import_folder(carpeta_origen, "buenas")

    assert (summary.accepted, summary.skipped, summary.rejected) == (2, 2, 2)
    motivos = {r.source.name: r.reason for r in summary.results}
    assert "duplicado" in motivos["a_copia.png"]
    assert "extensión" in motivos["notas.txt"]
    assert motivos["vacia.png"] == "archivo vacío"
    assert "no es una imagen" in motivos["rota.jpg"]
    # Los originales siguen intactos.
    assert all(p.read_bytes() == data for p, data in originales.items())
    # Copias exactas en la carpeta de la clase, con metadatos pendientes.
    for result in summary.results:
        if result.record:
            copia = manager.absolute_path(result.record)
            assert copia.parent.name == "buenas"
            assert copia.read_bytes() == result.source.read_bytes()
            assert result.record["cap_id"] == config.PENDING_ID
            assert result.record["lot_id"] == config.PENDING_ID
            assert result.record["source"] == dm.SOURCE_IMPORT
            assert result.record["original_filename"] == result.source.name
    assert len(manager.records) == 2


def test_importar_subcarpetas_solo_con_opcion(manager, carpeta_origen):
    summary = manager.import_folder(carpeta_origen, "malas", recursive=True)
    assert summary.accepted == 3
    assert any(r["filename"].endswith(".webp") for r in manager.records)


def test_simulacion_no_copia_nada(manager, carpeta_origen):
    summary = manager.import_folder(carpeta_origen, "buenas", dry_run=True)
    assert summary.accepted == 2
    assert list((manager.dataset_dir / "buenas").iterdir()) == []
    assert not manager.metadata_csv.exists()


def test_reimportar_detecta_duplicados(manager, carpeta_origen):
    manager.import_folder(carpeta_origen, "buenas")
    segunda = manager.import_folder(carpeta_origen, "buenas")
    assert segunda.accepted == 0
    assert len(manager.records) == 2


def test_no_importa_desde_el_propio_dataset(manager):
    with pytest.raises(DatasetError, match="dentro del dataset"):
        manager.import_folder(manager.dataset_dir / "buenas", "buenas")


def test_carpeta_de_origen_inexistente(manager, tmp_path):
    with pytest.raises(DatasetError, match="no existe"):
        manager.import_folder(tmp_path / "no_existe", "buenas")


# --- Correcciones ----------------------------------------------------------------------------

def test_corregir_etiqueta_mueve_archivo_y_metadatos(manager, make_image):
    record = manager.save_frame(make_image(1), "buenas", "tapa_0001")
    viejo = manager.absolute_path(record)
    manager.relabel(record["image_id"], "malas", defect_type="perforacion")

    nuevo = manager.absolute_path(record)
    assert not viejo.exists() and nuevo.is_file()
    assert nuevo.parent.name == "malas" and nuevo.name.startswith("malas_")
    assert (record["label"], record["class_id"], record["defect_type"]) == ("malas", "0", "perforacion")
    assert DatasetManager(manager.dataset_dir).get(record["image_id"])["label"] == "malas"


def test_corregir_etiqueta_de_toda_una_tapa(manager, make_image):
    for seed in range(3):
        manager.save_frame(make_image(seed), "buenas", "tapa_0001")
    manager.relabel_cap("tapa_0001", "malas")
    assert {r["label"] for r in manager.records} == {"malas"}
    assert len(list((manager.dataset_dir / "malas").iterdir())) == 3


def test_corregir_una_sola_foto_de_una_tapa_con_varias_se_rechaza(manager, make_image):
    a = manager.save_frame(make_image(1), "buenas", "tapa_0001")
    manager.save_frame(make_image(2), "buenas", "tapa_0001")
    with pytest.raises(DatasetError, match="ya está registrada"):
        manager.relabel(a["image_id"], "malas")


def test_corregir_etiqueta_revierte_si_falla_el_guardado(manager, make_image, monkeypatch):
    record = manager.save_frame(make_image(1), "buenas", "tapa_0001")
    original = dict(record)

    def falla():
        raise DatasetError("fallo simulado")

    monkeypatch.setattr(manager, "save", falla)
    with pytest.raises(DatasetError):
        manager.relabel(record["image_id"], "malas")
    assert record == original
    assert manager.absolute_path(record).is_file()
    assert list((manager.dataset_dir / "malas").iterdir()) == []


def test_asignar_tapa_y_lote_a_importadas(manager, carpeta_origen):
    manager.import_folder(carpeta_origen, "buenas")
    for record in list(manager.records):
        manager.update_record(record["image_id"], cap_id="tapa_0010", lot_id="lote_02")
    recargado = DatasetManager(manager.dataset_dir)
    assert {(r["cap_id"], r["lot_id"]) for r in recargado.records} == {("tapa_0010", "lote_02")}


def test_borrar_imagen_elimina_archivo_y_registro(manager, make_image):
    record = manager.save_frame(make_image(1), "buenas", "tapa_0001")
    path = manager.absolute_path(record)
    manager.delete_image(record["image_id"])
    assert not path.exists()
    assert DatasetManager(manager.dataset_dir).records == []


# --- Estadísticas ---------------------------------------------------------------------------------

def test_estadisticas_dataset_vacio(manager):
    stats = manager.stats()
    assert stats["total_images"] == 0
    assert stats["images_by_label"] == {"buenas": 0, "malas": 0}
    assert stats["percent_by_label"] == {"buenas": 0.0, "malas": 0.0}
    assert stats["physical_caps"] == 0


def test_estadisticas(manager, make_image, carpeta_origen):
    manager.save_frame(make_image(10), "buenas", "tapa_0001", "lote_01")
    manager.save_frame(make_image(11), "buenas", "tapa_0001", "lote_01")
    manager.save_frame(make_image(12), "malas", "tapa_0002", "lote_02", defect_type="grieta")
    manager.import_folder(carpeta_origen, "malas")   # 2 pendientes

    stats = manager.stats()
    assert stats["total_images"] == 5
    assert stats["images_by_label"] == {"buenas": 2, "malas": 3}
    assert stats["percent_by_label"] == {"buenas": 40.0, "malas": 60.0}
    assert stats["physical_caps"] == 2
    assert stats["physical_caps_by_label"] == {"buenas": 1, "malas": 1}
    assert stats["lots"] == 2
    assert stats["pending_cap_id"] == 2
    assert stats["defect_types_malas"] == {"grieta": 1, "sin_determinar": 2}
    assert stats["sources"] == {"camara": 3, "importacion": 2}
