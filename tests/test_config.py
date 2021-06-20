from vfm.config import DEFAULTS, deep_merge, load_config


def test_load_default_config(cfg):
    assert cfg["lda"]["n_topics"] == 3
    assert cfg["lda"]["max_df"] == 0.99
    assert cfg["lda"]["min_df"] == 0.002
    assert cfg["preprocess"]["min_unique_ratio"] == 0.5
    assert "_root" in cfg


def test_deep_merge_override(tmp_path):
    p = tmp_path / "config.yaml"
    p.write_text("models:\n  bert:\n    epochs: 5\nlda:\n  n_topics: 4\n", encoding="utf-8")
    cfg = load_config(p)
    assert cfg["models"]["bert"]["epochs"] == 5
    # 未被覆盖的默认值保留
    assert cfg["models"]["bert"]["max_len"] == DEFAULTS["models"]["bert"]["max_len"]
    assert cfg["lda"]["n_topics"] == 4
    assert cfg["_root"] == str(tmp_path.resolve())


def test_deep_merge_does_not_mutate_defaults():
    before = DEFAULTS["lda"]["n_topics"]
    merged = deep_merge(DEFAULTS, {"lda": {"n_topics": 9}})
    assert merged["lda"]["n_topics"] == 9
    assert DEFAULTS["lda"]["n_topics"] == before
