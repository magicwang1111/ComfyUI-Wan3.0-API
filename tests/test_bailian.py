from dataclasses import replace
from unittest import mock

import numpy as np
import pytest

from wan3_api import config, nodes
from wan3_api.bailian import BailianClient, BailianError, BailianTaskError, build_payload, video_result
from wan3_api.models import TaskSubmission, UploadedObject, WanVideoRequest

WS = "https://ws-test.cn-beijing.maas.aliyuncs.com/api/v1"


def settings(**kwargs):
    return config.load_bailian_config({"bailian_api_key": "test-secret", "bailian_base_url": WS, **kwargs})


def request(**kwargs):
    return replace(WanVideoRequest("3.0", "demo", "720P", "16:9", 5, "session"), **kwargs)


def response(body, status=200):
    result = mock.Mock(status_code=status)
    result.json.return_value = body
    return result


def test_config():
    with mock.patch.dict("os.environ", {}, clear=True):
        assert config.load_provider({"provider": "Bailian"}) == "bailian"
        assert config.load_bailian_config({"bailian_api_key": "k"}).base_url == "https://dashscope.aliyuncs.com/api/v1"
        assert settings().base_url == WS
        assert settings(bailian_base_url="ws-test.cn-beijing.maas.aliyuncs.com").base_url == WS
        assert settings(bailian_base_url=WS + "/").base_url == WS
        assert settings().poll_interval == 15
        with pytest.raises(ValueError, match="bailian_api_key"):
            config.load_bailian_config({"opc_api_key": "other"})
    with mock.patch.dict("os.environ", {"BAILIAN_API_KEY": "env-key"}, clear=True):
        assert config.load_bailian_config({}).api_key == "env-key"


@pytest.mark.parametrize("url", [
    "http://host/api/v1", "https://host/compatible-mode/v1", "https://user:pw@host", "https://host/api/v1?x=1",
])
def test_invalid_base_url(url):
    with pytest.raises(ValueError):
        settings(bailian_base_url=url)


def test_payload_uses_native_model_names():
    assert build_payload(request())["model"] == "wan3.0-video"
    assert build_payload(request(model_version="3.0-prime"))["model"] == "wan3.0-video-prime"


def test_submit_and_query_http_contract():
    with BailianClient(settings()) as client:
        client.session.request = mock.Mock(return_value=response(
            {"output": {"task_status": "PENDING", "task_id": "t-1"}, "request_id": "req"}))
        assert client.create_video(request(), prompt_required=True) == TaskSubmission("t-1", "req")
        call = client.session.request.call_args
        assert call.args == ("POST", WS + "/services/aigc/video-generation/video-synthesis")
        assert call.kwargs["json"] == build_payload(request())
        assert call.kwargs["headers"]["X-DashScope-Async"] == "enable"
        assert call.kwargs["headers"]["Authorization"] == "Bearer test-secret"
        client.describe_task("t-1")
        assert client.session.request.call_args.args == ("GET", WS + "/tasks/t-1")


def test_error_envelope_and_failed_task():
    with BailianClient(settings()) as client:
        client.session.request = mock.Mock(return_value=response(
            {"code": "InvalidApiKey", "message": "bad test-secret", "request_id": "r"}, 401))
        with pytest.raises(BailianError, match="Bailian HTTP 401: InvalidApiKey") as exc:
            client.create_video(request(), prompt_required=True)
        assert "test-secret" not in str(exc.value)
        with pytest.raises(BailianTaskError, match="InvalidParameter") as exc:
            client.check_task({"output": {"task_id": "t", "task_status": "FAILED", "code": "InvalidParameter",
                                          "message": "mutually exclusive"}}, "t")
        assert exc.value.terminal


def test_success_without_url():
    with pytest.raises(BailianTaskError, match="Bailian task t"):
        video_result({"output": {"task_status": "SUCCEEDED"}}, TaskSubmission("t", "r"))


@pytest.mark.parametrize("mode", ["text", "reference"])
def test_generation_nodes_route_to_bailian(mode):
    image = np.zeros((1, 256, 256, 3), dtype=np.float32)
    oss = mock.MagicMock()
    oss.__enter__.return_value = oss
    oss.upload.return_value = UploadedObject("tmp/image", "https://host/image.jpg")
    cfg = {"provider": "bailian", "bailian_api_key": "test", "bailian_base_url": WS}
    with (
        mock.patch.object(nodes, "load_json_config", return_value=cfg),
        mock.patch.object(nodes, "load_oss_config", return_value=config.OssConfig("host", "id", "secret", "bucket", "tmp", 86400, True)),
        mock.patch("wan3_api.opc.requests.Session.request", side_effect=[
            response({"output": {"task_id": "t-1", "task_status": "PENDING"}, "request_id": "r"}),
            response({"output": {"task_status": "SUCCEEDED", "video_url": "https://host/v.mp4"}}),
        ]) as http,
        mock.patch.object(nodes, "OssClient", return_value=oss),
    ):
        if mode == "text":
            result = nodes.WanTextToVideo().generate("3.0-prime", "demo", "480P", "16:9", 5)
        else:
            result = nodes.WanReferenceToVideo().generate("3.0", "demo", "720P", "16:9", 5, reference_images=image)
    assert result == ("https://host/v.mp4", "t-1", "t-1")
    first = http.call_args_list[0]
    assert first.args[1] == WS + "/services/aigc/video-generation/video-synthesis"
    payload = first.kwargs["json"]
    assert payload["model"] == ("wan3.0-video-prime" if mode == "text" else "wan3.0-video")
    if mode == "reference":
        assert payload["input"]["media"] == [{"type": "reference_image", "url": "https://host/image.jpg"}]


def test_query_node():
    cfg = {"provider": "bailian", "bailian_api_key": "test"}
    detail = {"output": {"task_status": "SUCCEEDED", "video_url": "https://host/v.mp4"}}
    with (
        mock.patch.object(nodes, "load_json_config", return_value=cfg),
        mock.patch.object(BailianClient, "describe_task", return_value=detail),
    ):
        assert nodes.WanQueryTask().query("t-1", False)[:2] == ("SUCCEEDED", "https://host/v.mp4")
