"""build_ambience_library script: every test patches requests.post. No network."""

import io
from unittest.mock import MagicMock, patch

import pytest
from pydub.generators import Sine

from backend.scripts import build_ambience_library as script

SECRET = "sk-test-secret-key-123"


def _mp3(ms=800, gain=-10):
    buf = io.BytesIO()
    Sine(300).to_audio_segment(duration=ms).apply_gain(gain).export(buf, format="mp3")
    return buf.getvalue()


def _resp(body=None, status=200, ctype="audio/mpeg"):
    body = _mp3() if body is None else body
    r = MagicMock()
    r.status_code = status
    r.headers = {"Content-Type": ctype}
    r.iter_content.return_value = iter([body])
    r.raw.read.return_value = body
    r.content = body
    r.__enter__.return_value = r
    r.__exit__.return_value = False
    return r


@pytest.fixture(autouse=True)
def _key(monkeypatch):
    monkeypatch.setattr(script.settings, "ELEVENLABS_API_KEY", SECRET, raising=False)


@pytest.fixture
def post():
    with patch.object(script.requests, "post") as p:
        p.side_effect = lambda *a, **k: _resp()
        yield p


def _read_limited_ok(monkeypatch):
    monkeypatch.setattr(script, "_read_limited", lambda response, limit: response.content)


@pytest.mark.unit
class TestDryRun:
    def test_no_posts_and_lists_files(self, tmp_path, post, capsys):
        assert script.main(["--out", str(tmp_path), "--beds", "rain", "night", "--variants", "2"]) == 0
        post.assert_not_called()
        out = capsys.readouterr().out
        for name in ("rain_1.mp3", "rain_2.mp3", "night_1.mp3", "night_2.mp3"):
            assert name in out
        assert "API calls needed: 4" in out
        assert list(tmp_path.iterdir()) == []

    def test_existing_not_counted(self, tmp_path, post, capsys):
        (tmp_path / "rain_1.mp3").write_bytes(b"x")
        script.main(["--out", str(tmp_path), "--beds", "rain", "--variants", "2"])
        assert "API calls needed: 1" in capsys.readouterr().out


@pytest.mark.unit
class TestArgBounds:
    @pytest.mark.parametrize("v", ["0", "6"])
    def test_variants_out_of_range(self, tmp_path, v):
        with pytest.raises(SystemExit):
            script.main(["--out", str(tmp_path), "--variants", v])

    def test_unknown_bed_rejected(self, tmp_path):
        with pytest.raises(SystemExit):
            script.main(["--out", str(tmp_path), "--beds", "lava"])

    @pytest.mark.parametrize("given,expected", [("1", 5.0), ("100", 22.0), ("12", 12.0)])
    def test_seconds_clamped(self, tmp_path, monkeypatch, post, given, expected):
        _read_limited_ok(monkeypatch)
        script.main(["--out", str(tmp_path), "--beds", "rain", "--variants", "1",
                     "--seconds", given, "--confirm"])
        assert post.call_args.kwargs["json"]["duration_seconds"] == expected


@pytest.mark.integration
class TestConfirm:
    def test_writes_files_atomically_and_skips_existing(self, tmp_path, monkeypatch, post, capsys):
        _read_limited_ok(monkeypatch)
        (tmp_path / "rain_1.mp3").write_bytes(b"keep")
        rc = script.main(["--out", str(tmp_path), "--beds", "rain", "--variants", "2", "--confirm"])
        assert rc == 0
        assert post.call_count == 1
        assert (tmp_path / "rain_1.mp3").read_bytes() == b"keep"
        assert script.is_mp3((tmp_path / "rain_2.mp3").read_bytes())
        assert not [p for p in tmp_path.iterdir() if p.name.endswith(".tmp")]
        kw = post.call_args.kwargs
        assert kw["allow_redirects"] is False and kw["stream"] is True
        captured = capsys.readouterr()
        assert SECRET not in captured.out + captured.err

    def test_nothing_to_do_makes_no_calls(self, tmp_path, post):
        (tmp_path / "rain_1.mp3").write_bytes(b"x")
        assert script.main(["--out", str(tmp_path), "--beds", "rain", "--variants", "1", "--confirm"]) == 0
        post.assert_not_called()

    def test_stops_at_max_calls(self, tmp_path, monkeypatch, post, capsys):
        _read_limited_ok(monkeypatch)
        monkeypatch.setattr(script, "MAX_CALLS", 2)
        rc = script.main(["--out", str(tmp_path), "--beds", "rain", "night", "--variants", "2", "--confirm"])
        assert rc != 0
        assert post.call_count == 2
        assert len(list(tmp_path.glob("*.mp3"))) == 2
        assert "deferred" in capsys.readouterr().out

    @pytest.mark.parametrize("make", [
        pytest.param(lambda: _resp(_mp3(gain=-90)), id="silent"),
        pytest.param(lambda: _resp(b"not an mp3 at all"), id="non-mp3"),
        pytest.param(lambda: _resp(b"", status=302), id="redirect"),
        pytest.param(lambda: _resp(b"err", status=500), id="http-error"),
        pytest.param(lambda: _resp(ctype="text/html"), id="bad-content-type"),
    ])
    def test_bad_responses_not_written(self, tmp_path, monkeypatch, make, capsys):
        _read_limited_ok(monkeypatch)
        with patch.object(script.requests, "post", side_effect=lambda *a, **k: make()) as p:
            rc = script.main(["--out", str(tmp_path), "--beds", "rain", "--variants", "1", "--confirm"])
        assert rc != 0
        assert p.call_count == 1
        assert list(tmp_path.iterdir()) == []
        captured = capsys.readouterr()
        assert SECRET not in captured.out + captured.err

    def test_missing_key_exits_nonzero_without_post(self, tmp_path, monkeypatch, post):
        monkeypatch.setattr(script.settings, "ELEVENLABS_API_KEY", "", raising=False)
        assert script.main(["--out", str(tmp_path), "--beds", "rain", "--variants", "1", "--confirm"]) == 1
        post.assert_not_called()

    def test_network_exception_does_not_leak_key(self, tmp_path, capsys):
        with patch.object(script.requests, "post", side_effect=RuntimeError(f"boom {SECRET}")):
            rc = script.main(["--out", str(tmp_path), "--beds", "rain", "--variants", "1", "--confirm"])
        assert rc != 0
        captured = capsys.readouterr()
        assert SECRET not in captured.out + captured.err
