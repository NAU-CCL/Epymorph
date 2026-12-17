from io import BytesIO
from unittest.mock import Mock

import pytest
import requests
from requests import Response

from epymorph import cache
from epymorph.error import GeographyError
from epymorph.geography import us_tiger

URL = "https://www2.census.gov/geo/tiger/TIGER2020/STATE/tl_2020_us_state.zip"


@pytest.fixture
def empty_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "CACHE_PATH", tmp_path)
    monkeypatch.delenv("EPYMORPH_CACHE_DISABLED", raising=False)
    monkeypatch.delenv("EPYMORPH_CACHE_DISABLED_PATHS", raising=False)
    return tmp_path


def _response(status_code: int, content: bytes) -> Response:
    response = Response()
    response.status_code = status_code
    response.url = URL
    response.raw = BytesIO(content)
    return response


def _load_states():
    config = us_tiger._get_states_config(2020)
    assert config.urls == [URL]
    return us_tiger._load_tiger_data(config, ignore_geometry=True)


@pytest.mark.parametrize(
    "download",
    [
        Mock(return_value=_response(403, b"Request Rejected")),
        Mock(side_effect=requests.ConnectionError("Connection refused")),
    ],
    ids=["denied", "error"],
)
def test_failed_download_names_the_url(empty_cache, monkeypatch, download):
    monkeypatch.setattr(cache.requests, "get", download)

    with pytest.raises(GeographyError) as exc:
        _load_states()

    message = str(exc.value)
    assert "local cache" in message
    assert "U.S. Census Bureau" in message
    assert URL in message
    assert "try again" in message
    assert isinstance(exc.value.__cause__, requests.RequestException)


def test_malformed_file_names_the_url(empty_cache, monkeypatch):
    monkeypatch.setattr(
        cache.requests, "get", Mock(return_value=_response(200, b"not a zip file"))
    )

    with pytest.raises(GeographyError) as exc:
        _load_states()

    message = str(exc.value)
    assert URL in message
    assert "could not be read" in message
    assert isinstance(exc.value.__cause__, cache.FileReadError)
    assert not (empty_cache / us_tiger._url_to_cache_path(URL)).exists()
