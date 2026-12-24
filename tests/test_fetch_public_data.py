"""Tests for pinned dataset downloads; no network access."""
from __future__ import annotations

import hashlib
from io import BytesIO

import pytest

from analysis import fetch_public_data as fetcher

PAYLOAD = b"published figure data fixture"
ITEM = ("data.csv", len(PAYLOAD), hashlib.md5(PAYLOAD).hexdigest(),
        hashlib.sha256(PAYLOAD).hexdigest())


def test_fetch_pinned_data(tmp_path, monkeypatch):
    calls = []

    def response(url, timeout):
        calls.append((url, timeout))
        return BytesIO(PAYLOAD)

    monkeypatch.setattr(fetcher, "urlopen", response)
    result = fetcher.fetch(123, ITEM, tmp_path, False)
    assert result.read_bytes() == PAYLOAD
    assert len(calls) == 1
    assert fetcher.fetch(123, ITEM, tmp_path, True) == result
    assert len(calls) == 1


def test_bad_download_not_saved(tmp_path, monkeypatch):
    monkeypatch.setattr(fetcher, "urlopen", lambda *a, **k: BytesIO(b"corrupt"))
    with pytest.raises(ValueError):
        fetcher.fetch(123, ITEM, tmp_path, False)
    assert list((tmp_path / "external_zenodo_123").iterdir()) == []


def test_different_existing_data_not_overwritten(tmp_path, monkeypatch):
    dest = tmp_path / "external_zenodo_123" / "data.csv"
    dest.parent.mkdir()
    dest.write_bytes(b"wrong")

    def no_network(*args, **kwargs):
        raise AssertionError("unexpected network")

    monkeypatch.setattr(fetcher, "urlopen", no_network)
    with pytest.raises(ValueError):
        fetcher.fetch(123, ITEM, tmp_path, False)
    assert dest.read_bytes() == b"wrong"


def test_size_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(fetcher, "urlopen", lambda *a, **k: BytesIO(PAYLOAD + b"!"))
    with pytest.raises(ValueError, match="exceeded"):
        fetcher.fetch(123, ITEM, tmp_path, False)
    assert list((tmp_path / "external_zenodo_123").iterdir()) == []


def test_check_only_missing_never_downloads(tmp_path, monkeypatch):
    def no_network(*args, **kwargs):
        raise AssertionError("unexpected network")

    monkeypatch.setattr(fetcher, "urlopen", no_network)
    with pytest.raises(ValueError):
        fetcher.fetch(123, ITEM, tmp_path, True)
