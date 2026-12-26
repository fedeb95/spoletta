import pytest


@pytest.fixture(autouse=True)
def private_cache(tmp_path_factory, monkeypatch):
    """Tests never touch the user's cache of decodings."""
    monkeypatch.setenv("SPOLETTA_CACHE", str(tmp_path_factory.mktemp("cache")))


@pytest.fixture(autouse=True)
def private_state(tmp_path_factory, monkeypatch):
    """Tests never touch the user's recorder status."""
    monkeypatch.setenv("SPOLETTA_STATE", str(tmp_path_factory.mktemp("state")))


@pytest.fixture(autouse=True, scope="session")
def private_qt_settings(tmp_path_factory):
    """Tests never touch the user's settings of the window (QSettings)."""
    try:
        from PySide6 import QtCore
    except ImportError:
        return
    path = str(tmp_path_factory.mktemp("qtsettings"))
    for fmt in (QtCore.QSettings.Format.NativeFormat, QtCore.QSettings.Format.IniFormat):
        QtCore.QSettings.setPath(fmt, QtCore.QSettings.Scope.UserScope, path)
