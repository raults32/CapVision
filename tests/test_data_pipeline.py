"""Pruebas del pipeline tf.data (software/data_pipeline.py) y del preprocesamiento.

Usan imágenes sintéticas en carpetas temporales; nunca el dataset real.
"""

import numpy as np
import pytest

from software import config
from software import data_pipeline as dp
from software import image_processing as ip
from software.model import build_model


def samples_of(split_env, names=("train", "validation")):
    dataset_dir, splits_dir, _ = split_env
    return dp.load_split_samples(names, splits_dir, dataset_dir)


# --- Manifiestos -----------------------------------------------------------------

def test_carga_y_mapeo_de_etiquetas(split_env):
    samples = samples_of(split_env)
    assert {k: len(v) for k, v in samples.items()} == {"train": 6, "validation": 2}
    for s in samples["train"]:
        assert s.label == config.CLASS_MAPPING[s.path.parent.name]
        assert s.path.is_file()
    assert dp.class_counts(samples["train"]) == {"buenas": 3, "malas": 3}


def test_manifiesto_inexistente(tmp_path):
    with pytest.raises(dp.PipelineError, match="No existe el manifiesto"):
        dp.read_manifest(tmp_path / "train.csv")


def test_manifiesto_sin_columnas(tmp_path, manifest_writer):
    path = manifest_writer(tmp_path / "train.csv", [{"image_id": "a"}], header=["image_id", "relative_path"])
    with pytest.raises(dp.PipelineError, match="faltan las columnas"):
        dp.read_manifest(path)


def test_manifiesto_vacio(tmp_path, manifest_writer):
    path = manifest_writer(tmp_path / "train.csv", [])
    with pytest.raises(dp.EmptyDatasetError):
        dp.read_manifest(path)


def test_dataset_vacio_no_crea_tf_data():
    with pytest.raises(dp.EmptyDatasetError):
        dp.make_dataset([])


@pytest.mark.parametrize("change, message", [
    ({"label": "regulares"}, "etiqueta desconocida"),
    ({"class_id": "0"}, "no coincide"),
    ({"relative_path": "buenas/no_existe.png"}, "no existe el archivo"),
    ({"relative_path": "C:/fuera/foto.png"}, "ruta relativa inválida"),
    ({"relative_path": "../fuera.png"}, "ruta relativa inválida"),
    ({"relative_path": "buenas/nota.txt"}, "extensión"),
    ({"roi": "1,2,3"}, "ROI inválida"),
])
def test_filas_invalidas(split_env, change, message):
    dataset_dir, _, rows = split_env
    bad = dict(rows["train"][0], **change)       # es una 'buena' con class_id 1
    with pytest.raises(dp.PipelineError, match=message):
        dp.validate_rows([bad], dataset_dir, "train")


def test_image_id_duplicado(split_env):
    dataset_dir, _, rows = split_env
    with pytest.raises(dp.PipelineError, match="duplicado"):
        dp.validate_rows([rows["train"][0], rows["train"][0]], dataset_dir)


def test_no_depende_del_orden_alfabetico(split_env):
    """'buenas' va antes que 'malas' alfabéticamente, pero su etiqueta es 1."""
    samples = samples_of(split_env)["train"]
    assert {s.path.parent.name: s.label for s in samples} == {"buenas": 1, "malas": 0}


# --- Separación entre conjuntos (fuga) -----------------------------------------------

def test_fuga_de_imagen_entre_train_y_test(split_env, manifest_writer):
    dataset_dir, splits_dir, rows = split_env
    manifest_writer(splits_dir / "test.csv", rows["test"] + [rows["train"][0]])
    with pytest.raises(dp.PipelineError, match="Fuga"):
        dp.load_split_samples(("train", "validation"), splits_dir, dataset_dir)


def test_fuga_de_taparrosca_entre_train_y_validation(split_env, manifest_writer):
    dataset_dir, splits_dir, rows = split_env
    leaked = dict(rows["validation"][0], cap_id=rows["train"][0]["cap_id"])
    manifest_writer(splits_dir / "validation.csv", [leaked] + rows["validation"][1:])
    with pytest.raises(dp.PipelineError, match="Fuga"):
        dp.load_split_samples(("train", "validation"), splits_dir, dataset_dir)


def test_entrenamiento_no_lee_test(split_env):
    samples = samples_of(split_env)
    assert set(samples) == {"train", "validation"}
    ids = {s.image_id for rows in samples.values() for s in rows}
    _, _, rows = split_env
    assert ids.isdisjoint({r["image_id"] for r in rows["test"]})


def test_split_desactualizado(tmp_path):
    import hashlib
    import json
    meta = tmp_path / "images.csv"
    meta.write_text("a,b\n", encoding="utf-8")
    (tmp_path / "split_config.json").write_text(
        json.dumps({"metadata_sha256": hashlib.sha256(meta.read_bytes()).hexdigest()}), encoding="utf-8")
    assert dp.split_is_stale(tmp_path, meta) is False
    meta.write_text("a,b\n1,2\n", encoding="utf-8")
    assert dp.split_is_stale(tmp_path, meta) is True


# --- Preprocesamiento ---------------------------------------------------------------

def test_carga_rgb_uint8_128(tmp_path, write_image):
    bgr = np.zeros((240, 320, 3), dtype=np.uint8)
    bgr[..., 0] = 255                                       # azul puro en BGR
    path = write_image(tmp_path / "azul.png", bgr)
    out = dp.load_image(path)
    assert out.shape == (128, 128, 3) and out.dtype == np.uint8
    centro = out[64, 64]
    assert centro.tolist() == [0, 0, 255]                   # azul en RGB


def test_pad_no_deforma(tmp_path, write_image):
    """Imagen 2:1 -> bandas negras arriba y abajo; el contenido conserva su proporción."""
    path = write_image(tmp_path / "ancha.png", np.full((100, 200, 3), 200, np.uint8))
    out = dp.load_image(path, aspect_strategy="pad")
    assert out[0].max() == 0 and out[-1].max() == 0         # bandas
    assert out[64].min() > 150                              # centro con contenido
    filas_con_contenido = int((out[:, 64, 0] > 100).sum())
    assert filas_con_contenido == pytest.approx(64, abs=2)  # 100/200 * 128


def test_crop_conserva_centro():
    img = np.zeros((100, 200, 3), np.uint8)
    img[:, 50:150] = 255
    sq = ip.make_square(img, "crop")
    assert sq.shape == (100, 100, 3) and sq.min() == 255
    with pytest.raises(ValueError):
        ip.make_square(img, "estirar")


def test_roi_del_manifiesto_se_aplica(tmp_path, write_image):
    img = np.zeros((240, 320, 3), np.uint8)
    img[60:180, 100:220] = 255                              # cuadrado blanco = ROI
    path = write_image(tmp_path / "roi.png", img)
    out = dp.load_image(path, roi="100,60,120,120")
    assert out.min() == 255


def test_parse_roi():
    assert ip.parse_roi("") is None and ip.parse_roi(None) is None
    assert ip.parse_roi("1,2,30,40") == (1, 2, 30, 40)
    for bad in ("1,2,3", "a,b,c,d", "0,0,0,10", "-1,0,5,5"):
        with pytest.raises(ValueError):
            ip.parse_roi(bad)


def test_imagen_corrupta_da_error_explicito(tmp_path):
    path = tmp_path / "rota.jpg"
    path.write_bytes(b"esto no es una imagen")
    with pytest.raises(dp.PipelineError, match="decodificar"):
        dp.load_image(path)
    sample = dp.Sample(path, 1, "", "img_x")
    with pytest.raises(dp.PipelineError, match="inválida"):
        dp.verify_images([sample])


# --- tf.data ----------------------------------------------------------------------

def test_lotes_y_tipos(split_env):
    ds = dp.make_dataset(samples_of(split_env)["train"], batch_size=4)
    batches = list(ds)
    assert [int(x.shape[0]) for x, _ in batches] == [4, 2]
    x, y = batches[0]
    assert x.shape[1:] == (128, 128, 3) and x.dtype.name == "float32"
    assert y.shape == (4, 1)
    assert set(np.unique(np.concatenate([b[1].numpy() for b in batches]))) == {0.0, 1.0}


def test_normalizacion_una_sola_vez(split_env):
    """El pipeline entrega 0-255; la capa Rescaling del modelo lleva a [0, 1]."""
    x, _ = next(iter(dp.make_dataset(samples_of(split_env)["train"], batch_size=6)))
    assert float(x.numpy().max()) > 1.0                       # no normalizado en el pipeline
    norm = build_model().get_layer("normalizacion")(x).numpy()
    assert 0.0 <= norm.min() and norm.max() <= 1.0
    assert norm.max() > 0.5                                    # no se dividió dos veces


def test_validacion_orden_fijo_y_sin_mezcla(split_env):
    val = samples_of(split_env)["validation"]
    ds = dp.make_dataset(val, batch_size=1)
    first = [float(y.numpy()[0, 0]) for _, y in ds]
    second = [float(y.numpy()[0, 0]) for _, y in ds]
    assert first == second == [float(s.label) for s in val]


def test_aumento_prohibido_fuera_de_entrenamiento(split_env):
    from software.augmentation import build_augmentation
    with pytest.raises(dp.PipelineError, match="solo se permite"):
        dp.make_dataset(samples_of(split_env)["validation"], training=False, augmentation=build_augmentation())


def test_pipeline_igual_a_inferencia(split_env):
    """El tensor del pipeline coincide con prepare_for_model (ruta de inferencia)."""
    s = samples_of(split_env)["validation"][0]
    x, _ = next(iter(dp.make_dataset([s], batch_size=1)))
    from software.dataset_manager import read_image
    expected = ip.prepare_for_model(read_image(s.path))
    np.testing.assert_array_equal(x.numpy()[0].astype(np.uint8), expected)


def test_pesos_de_clase(split_env):
    weights = dp.compute_class_weights(samples_of(split_env)["train"])
    assert weights == {1: 1.0, 0: 1.0}
    solo_buenas = [s for s in samples_of(split_env)["train"] if s.label == 1]
    with pytest.raises(dp.PipelineError):
        dp.compute_class_weights(solo_buenas)


def test_manifiesto_antiguo_sin_roi(split_env, manifest_writer):
    dataset_dir, splits_dir, rows = split_env
    header = [c for c in rows["train"][0] if c != "roi"]
    path = manifest_writer(splits_dir / "train.csv", rows["train"], header=header)
    samples = dp.validate_rows(dp.read_manifest(path), dataset_dir)
    assert all(s.roi == "" for s in samples)


def test_division_incluye_roi():
    from software.dataset_split import SPLIT_FIELDS
    assert "roi" in SPLIT_FIELDS

