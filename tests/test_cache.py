import threading
import time

import pandas as pd
import pytest
from PIL import Image

from backend.contract import DatasetInfo, DatasetType
from backend.profiling import engine


@pytest.fixture(autouse=True)
def isolated_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(engine, "CACHE_DIR", tmp_path / "cache")
    engine._MEMORY.clear()
    for k in engine.stats:
        engine.stats[k] = 0
    yield
    engine._MEMORY.clear()


def _csv(tmp_path, name="d", rows=5) -> DatasetInfo:
    path = tmp_path / f"{name}.csv"
    pd.DataFrame({"a": range(rows), "b": ["x"] * rows}).to_csv(path, index=False)
    return DatasetInfo(dataset_id=name, user_id="u", name=path.name,
                       type=DatasetType.CSV, path=str(path))


def test_memory_then_disk_hit(tmp_path):
    info = _csv(tmp_path)
    engine.get_profile(info)
    engine.get_profile(info)
    assert engine.stats == {"memory_hit": 1, "disk_hit": 0, "miss": 1}
    engine._MEMORY.clear()  # simule un redémarrage du serveur
    engine.get_profile(info)
    assert engine.stats == {"memory_hit": 1, "disk_hit": 1, "miss": 1}


def test_version_bump_invalidates(tmp_path):
    info = _csv(tmp_path)
    engine.get_profile(info)
    info.data_version += 1  # un module vient de modifier les données
    engine.get_profile(info)
    assert engine.stats["miss"] == 2


def test_file_modified_without_version_bump(tmp_path):
    info = _csv(tmp_path, rows=5)
    assert engine.get_profile(info).indicators["n_rows"] == 5
    pd.DataFrame({"a": range(9), "b": ["x"] * 9}).to_csv(info.path, index=False)  # modif manuelle
    assert engine.get_profile(info).indicators["n_rows"] == 9
    assert engine.stats["miss"] == 2


def test_explicit_invalidate_removes_memory_and_disk(tmp_path):
    info = _csv(tmp_path)
    engine.get_profile(info)
    assert (engine.CACHE_DIR / "d.json").exists()
    engine.invalidate("d")
    assert not (engine.CACHE_DIR / "d.json").exists() and "d" not in engine._MEMORY
    engine.get_profile(info)
    assert engine.stats["miss"] == 2


def test_params_are_part_of_the_key(tmp_path):
    info = _csv(tmp_path)
    engine.get_profile(info)
    engine.get_profile(info, label_column="b")
    assert engine.stats["miss"] == 2
    engine.get_profile(info, label_column="b")
    assert engine.stats["memory_hit"] == 1


def test_corrupt_cache_file_is_ignored(tmp_path):
    info = _csv(tmp_path)
    engine.get_profile(info)
    engine._MEMORY.clear()
    (engine.CACHE_DIR / "d.json").write_text("{pas du json", encoding="utf-8")
    assert engine.get_profile(info).indicators["n_rows"] == 5  # recalculé, sans erreur
    assert engine.stats["miss"] == 2


def test_schema_version_change_invalidates(tmp_path, monkeypatch):
    info = _csv(tmp_path)
    engine.get_profile(info)
    monkeypatch.setattr(engine, "PROFILE_SCHEMA_VERSION", 2)
    engine.get_profile(info)
    assert engine.stats["miss"] == 2


def test_concurrent_calls_compute_once(tmp_path, monkeypatch):
    info = _csv(tmp_path)
    calls = []
    real = engine.profile_csv

    def slow(i, **p):
        calls.append(1)
        time.sleep(0.3)
        return real(i, **p)

    monkeypatch.setattr(engine, "profile_csv", slow)
    threads = [threading.Thread(target=engine.get_profile, args=(info,)) for _ in range(6)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len(calls) == 1


def test_memory_eviction_keeps_disk_copy(tmp_path, monkeypatch):
    monkeypatch.setattr(engine, "MAX_MEMORY_ENTRIES", 2)
    infos = [_csv(tmp_path, name=f"d{i}") for i in range(3)]
    for info in infos:
        engine.get_profile(info)
    assert len(engine._MEMORY) == 2 and "d0" not in engine._MEMORY
    engine.get_profile(infos[0])
    assert engine.stats["disk_hit"] == 1


def test_images_adding_a_file_invalidates(tmp_path):
    folder = tmp_path / "imgs" / "chat"
    folder.mkdir(parents=True)
    Image.new("RGB", (80, 80), "red").save(folder / "a.png")
    info = DatasetInfo(dataset_id="img", user_id="u", name="imgs",
                       type=DatasetType.IMAGES, path=str(tmp_path / "imgs"))
    assert engine.get_profile(info).indicators["n_images"] == 1
    Image.new("RGB", (80, 80), "blue").save(folder / "b.png")
    assert engine.get_profile(info).indicators["n_images"] == 2


def test_unsafe_dataset_id_is_rejected(tmp_path):
    info = _csv(tmp_path)
    info.dataset_id = "../evil"
    with pytest.raises(ValueError):
        engine.get_profile(info)