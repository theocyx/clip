from pathlib import Path

from app import experiments
from app.pipeline import style


def test_window_mid_clip():
    assert style.like_sub_window(30, 4.5, 26, [], 2.5, 0.45) == (13.5, 16.0)


def test_window_avoids_other_cards():
    win = style.like_sub_window(30, 4.5, 26, [(12.0, 15.2)], 2.5, 0.45)
    assert win == (15.5, 18.0)


def test_window_none_when_short_or_full():
    assert style.like_sub_window(10, 4.5, 6, [], 2.5) is None
    assert style.like_sub_window(30, 4.5, 16, [(12.0, 15.2)], 2.5, 0.45) is None


def test_png(tmp_path: Path):
    out = tmp_path / "ls.png"
    assert style.like_sub_png(out) > 0 and out.exists()


def test_factor_default_on():
    spec = experiments.factors("clip")["rappel"]
    assert spec["default"] == "on" and spec["metric"] == "subs"


def test_tiktok_line():
    from app import worker

    assert "abonne-toi" in worker.TIKTOK_CTA
