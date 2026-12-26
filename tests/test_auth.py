"""The optional app password."""

import pytest

from ui.auth import app_password


@pytest.mark.parametrize("raw, expected", [
    ("long pass", "long pass"),
    ('"long pass"', "long pass"),       # quotes pasted into a host's settings
    ("  'long pass' ", "long pass"),
    ('"', '"'),
])
def test_password_ignores_wrapping_quotes(monkeypatch, raw, expected):
    monkeypatch.setenv("APP_PASSWORD", raw)
    assert app_password() == expected
