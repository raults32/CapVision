"""Pruebas de software/dataset_split.py: reproducibilidad y ausencia de fuga de datos."""

import json

import pytest

from software import config
from software.dataset_split import (
    SPLIT_NAMES,
    SplitError,
    check_leakage,
    load_split,
    split_records,
    write_split,
)


def make_records(caps_per_class=20, photos_per_cap=3, lots=4, start=0):
    """Registros sintéticos (sin archivos): varias fotos por taparrosca física."""
    records = []
    n = start
    for label in ("buenas", "malas"):
        for c in range(caps_per_class):
            cap = f"tapa_{label}_{c:03d}"
            for p in range(photos_per_cap):
                n += 1
                records.append({
                    "image_id": f"img_{n:05d}",
                    "relative_path": f"{label}/{label}_{n:05d}.jpg",
                    "label": label,
                    "class_id": str(config.CLASS_MAPPING[label]),
                    "cap_id": cap,
                    "lot_id": f"lote_{c % lots}",
                    "sha256": f"sha_{n}",
                })
    return records


def ids(result):
    return {name: [r["image_id"] for r in rows] for name, rows in result.assignments.items()}


def test_division_reproducible_con_la_misma_semilla():
    records = make_records()
    assert ids(split_records(records, seed=42)) == ids(split_records(list(reversed(records)), seed=42))


def test_semillas_distintas_dan_divisiones_distintas():
    records = make_records()
    assert ids(split_records(records, seed=42)) != ids(split_records(records, seed=7))


def test_conjuntos_independientes_y_completos():
    records = make_records()
    result = split_records(records)
    todas = [i for rows in ids(result).values() for i in rows]
    assert len(todas) == len(set(todas)) == len(records)
    assert check_leakage(result.assignments, records) == []


def test_sin_fuga_por_taparrosca():
    result = split_records(make_records())
    cap_split = {}
    for name, rows in result.assignments.items():
        for row in rows:
            assert cap_split.setdefault(row["cap_id"], name) == name


def test_estratificada_y_proporciones_aproximadas():
    result = split_records(make_records(caps_per_class=40))
    summary = result.summary["splits"]
    for name in SPLIT_NAMES:
        for label in config.CLASS_MAPPING:
            assert summary[name]["by_label"][label] > 0
    assert summary["train"]["percent"] == pytest.approx(70, abs=6)
    assert summary["validation"]["percent"] == pytest.approx(15, abs=6)
    assert summary["test"]["percent"] == pytest.approx(15, abs=6)


def test_pocas_taparroscas_se_rechaza():
    with pytest.raises(SplitError, match="al menos"):
        split_records(make_records(caps_per_class=3))


def test_dataset_vacio_se_rechaza():
    with pytest.raises(SplitError, match="vacío"):
        split_records([])


def test_pendientes_excluidas_con_advertencia():
    records = make_records()
    records[0]["cap_id"] = config.PENDING_ID
    result = split_records(records)
    assert [r["image_id"] for r in result.excluded] == [records[0]["image_id"]]
    assert any("EXCLUIDAS" in w for w in result.warnings)
    assert records[0]["image_id"] not in sum(ids(result).values(), [])


def test_pendientes_incluidas_solo_de_forma_explicita():
    records = make_records()
    records[0]["cap_id"] = config.PENDING_ID
    result = split_records(records, include_pending=True)
    assert result.excluded == []
    assert any("independientes" in w for w in result.warnings)


def test_duplicados_exactos_quedan_en_el_mismo_conjunto():
    records = make_records()
    a = records[0]
    b = next(r for r in records if r["label"] == a["label"] and r["cap_id"] != a["cap_id"])
    b["sha256"] = a["sha256"]
    result = split_records(records)
    where = {r["image_id"]: name for name, rows in result.assignments.items() for r in rows}
    assert where[a["image_id"]] == where[b["image_id"]]
    assert any("Duplicado exacto" in w for w in result.warnings)


def test_duplicado_con_etiquetas_distintas_impide_dividir():
    records = make_records()
    mala = next(r for r in records if r["label"] == "malas")
    mala["sha256"] = records[0]["sha256"]
    with pytest.raises(SplitError, match="contradictorias"):
        split_records(records)


def test_tapa_con_etiquetas_distintas_impide_dividir():
    records = make_records()
    records[0]["label"] = "malas"           # misma tapa con fotos buenas y una mala
    with pytest.raises(SplitError, match="taparrosca"):
        split_records(records)


def test_agrupar_por_lote_mantiene_lotes_completos():
    # Cada lote contiene tapas buenas y malas: el lote entero va a un solo conjunto.
    result = split_records(make_records(caps_per_class=30, lots=10), group_by="lot", min_groups=5,
                           recommended_groups=5)
    lot_split = {}
    for name, rows in result.assignments.items():
        for row in rows:
            assert lot_split.setdefault(row["lot_id"], name) == name
    assert len(lot_split) == 10
    assert check_leakage(result.assignments) == []


def test_pocos_lotes_se_rechaza():
    with pytest.raises(SplitError, match="El dataset"):
        split_records(make_records(lots=3), group_by="lot")


def test_proporciones_invalidas():
    with pytest.raises(ValueError):
        split_records(make_records(), ratios={"train": 0.8, "validation": 0.3, "test": 0.1})


def test_check_leakage_detecta_fuga():
    fila = {"image_id": "img_1", "cap_id": "tapa_1", "group_id": "tapa:tapa_1"}
    problemas = check_leakage({"train": [fila], "validation": [dict(fila)], "test": []})
    assert any("imagen" in p for p in problemas) and any("taparrosca" in p for p in problemas)


def test_escribir_y_leer_division(tmp_path):
    records = make_records()
    records[0]["cap_id"] = config.PENDING_ID
    metadata = tmp_path / "images.csv"
    metadata.write_text("contenido", encoding="utf-8")
    result = split_records(records, seed=42)
    paths = write_split(result, tmp_path / "splits", metadata)

    assert sorted(p.name for p in paths) == ["split_config.json", "test.csv", "train.csv", "validation.csv"]
    cfg = json.loads((tmp_path / "splits" / "split_config.json").read_text(encoding="utf-8"))
    assert cfg["seed"] == 42 and cfg["group_by"] == "cap"
    assert cfg["class_mapping"] == {"buenas": 1, "malas": 0}
    assert len(cfg["metadata_sha256"]) == 64
    assert cfg["excluded"][0]["image_id"] == records[0]["image_id"]
    loaded = load_split(tmp_path / "splits")
    assert {k: [r["image_id"] for r in v] for k, v in loaded["splits"].items()} == ids(result)


def test_leer_division_inexistente(tmp_path):
    assert load_split(tmp_path) is None
