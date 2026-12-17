from pathlib import Path
from unittest.mock import Mock, call

import pytest
import requests

from wan3_api import nodes


URL = 'https://cdn.example/video?signature=secret'


def response(status=200, chunks=(b'video',), **headers):
    result = requests.Response()
    result.status_code = status
    result.url = URL
    result.headers.update(headers)
    result._content_consumed = True

    def stream(chunk_size):
        for chunk in chunks:
            if isinstance(chunk, Exception):
                raise chunk
            yield chunk

    result.iter_content = stream
    return result


@pytest.fixture
def transfer(tmp_path, monkeypatch):
    get, wait = Mock(), Mock()
    hook = Mock(spec=['downloaded', 'before_download', 'refresh_video_url', 'defer_video_download'])
    hook.defer_video_download.return_value = None
    monkeypatch.setattr(nodes.requests, 'get', get)
    monkeypatch.setattr(nodes.time, 'sleep', wait)
    monkeypatch.setattr(nodes, '_workflow_hook', lambda: hook)
    monkeypatch.setattr(nodes.folder_paths, 'get_output_directory', lambda: str(tmp_path))
    monkeypatch.setattr(nodes.folder_paths, 'get_save_image_path', lambda *args: (str(tmp_path), 'video', 1, '', ''))
    return get, wait, hook


def download():
    result = nodes.WanPreviewVideo().download(URL)
    return Path(result['result'][0]).read_bytes()


def test_timeout_then_success(transfer):
    get, wait, hook = transfer
    get.side_effect = [requests.ConnectTimeout(URL), response(503), response(429), response()]
    assert download() == b'video'
    assert wait.call_count == 17
    assert get.call_count == 4
    assert get.call_args.kwargs['timeout'] == (30, 600)
    hook.defer_video_download.assert_not_called()


def partial():
    return response(200, [b'vi', requests.exceptions.ChunkedEncodingError(URL)],
                    **{'ETag': '"one"', 'Content-Length': '5'})


def test_range_resume_is_validated_and_only_new_bytes_are_charged(transfer):
    get, _, hook = transfer
    get.side_effect = [partial(), response(206, [b'deo'], **{'Content-Range': 'bytes 2-4/5', 'ETag': '"one"'})]
    assert download() == b'video'
    headers = get.call_args.kwargs['headers']
    assert headers['Range'] == 'bytes=2-' and headers['If-Range'] == '"one"'
    assert hook.downloaded.call_args_list == [call(2), call(3)]


@pytest.mark.parametrize('status', [200, 206, 416])
def test_invalid_range_or_changed_object_restarts_from_zero(transfer, status):
    get, _, hook = transfer
    retry = response(status, [b'new'], **{'Content-Range': 'bytes 0-2/3', 'ETag': '"two"'})
    get.side_effect = [partial(), retry, response(200, [b'new'])]
    assert download() == b'new'
    assert hook.downloaded.call_args_list == [call(2), call(-2), call(3)]


def test_expired_url_is_refreshed_once(transfer):
    get, _, hook = transfer
    hook.refresh_video_url.return_value = 'https://cdn.example/new'
    get.side_effect = [response(403), response()]
    assert download() == b'video'
    hook.refresh_video_url.assert_called_once_with(URL)
    assert get.call_args.args[0] == 'https://cdn.example/new'


def test_short_body_is_not_published_and_exhaustion_suspends(transfer, tmp_path):
    get, _, hook = transfer
    get.side_effect = [response(200, [b'x'], **{'Content-Length': '3'}) for _ in range(4)]
    hook.defer_video_download.return_value = ('pending',)
    assert nodes.WanPreviewVideo().download(URL) == ('pending',)
    assert not list(tmp_path.iterdir())
    assert sum(c.args[0] for c in hook.downloaded.call_args_list) == 0


def test_permanent_rejection_hides_signature_and_stops(transfer, caplog):
    get, wait, hook = transfer
    get.return_value = response(400)
    with pytest.raises(RuntimeError, match='HTTP 400') as error:
        download()
    assert 'secret' not in str(error.value) + caplog.text
    assert get.call_count == 1
    wait.assert_not_called()
    hook.defer_video_download.assert_not_called()
