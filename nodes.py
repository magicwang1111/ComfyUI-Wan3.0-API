from __future__ import annotations

import datetime as dt
import json
import logging
import os
import re
import sys
import time
import urllib.parse
import uuid

import requests

import folder_paths

from .config import load_json_config, load_oss_config, load_tencent_config, load_provider, load_vapeur_config, load_kuaizi_config, load_opc_config, load_bailian_config
from .opc import (
    OpcClient, OpcTaskError, OpcSubmissionUncertain,
    build_payload as opc_payload, validate_media as opc_validate_media, video_result as opc_result,
)
from .bailian import (
    BailianClient, build_payload as bailian_payload, validate_media as bailian_validate_media, video_result as bailian_result,
)
from .kuaizi import (
    KuaiziClient, KuaiziTaskError, KuaiziSubmissionUncertain,
    build_payload as kuaizi_payload, video_result as kuaizi_result,
)
from .vapeur import (
    VapeurClient, VapeurTaskError, VapeurSubmissionUncertain,
    build_payload as vapeur_payload, video_result as vapeur_result,
)
from .media import audio_to_blob, image_batch_to_blobs, image_files_to_blobs, video_to_blob
from .image_files import image_input_files, required_image_inputs
from .models import (
    AUDIO_GENERATION_OPTIONS,
    ASPECT_RATIOS,
    DURATIONS,
    MODEL_VERSIONS,
    RESOLUTIONS,
    SUPER_RESOLUTIONS,
    MediaBlob,
    TaskSubmission,
    WanVideoRequest,
)
from .oss_client import OssClient
from .tencent_vod import (
    FAILED_STATUSES,
    TERMINAL_STATUSES,
    TencentVodClient,
    TencentVodTaskError,
    sanitize_task,
    task_error,
    video_result,
)


NODE_CATEGORY = "Wan 3.0 API"
NODE_PREFIX = "Wan 3.0 API"
DEFAULT_VIDEO_FILENAME_PREFIX = "video/Wan3_%year%%month%%day%_%hour%%minute%%second%"


def _session_id() -> str:
    return f"wan3-{uuid.uuid4().hex[:24]}"


def _archive_reference(source):
    try:
        from server import PromptServer
    except ImportError:
        return
    save = getattr(getattr(PromptServer, 'instance', None), 'account_manager_reference', None)
    if save is not None:
        save(source)


def _archive_media(media):
    for blob, category, _ in media:
        if str(category).lower() in ('image', 'video'):
            _archive_reference(blob.data)


def _workflow_hook():
    """Account Manager's submit/collect hook, when the queue owner installed it.

    Returning None keeps this plugin's original synchronous behaviour, which is
    what happens on a stock ComfyUI or with the feature switched off.
    """
    try:
        from server import PromptServer
    except ImportError:
        return None
    return getattr(PromptServer.instance, "account_manager_wan_workflow", None)


def _hook_call(hook, name: str, *args, **kwargs):
    """Ask the hook one question; None means it does not take this call.

    Only a hook that lacks the method entirely is treated as "not managed".
    Any exception raised inside the hook propagates: once Account Manager has
    started handling a call, falling back to the synchronous path could send a
    second paid request for the same video.
    """
    method = getattr(hook, name, None)
    if method is None:
        return None
    return method(*args, **kwargs)


def _object_key(prefix: str, session_id: str, extension: str) -> str:
    date = dt.datetime.now().strftime("%Y%m%d")
    return f"{prefix}/wan3/{date}/{session_id}/{uuid.uuid4().hex}.{extension}"


def _file_info(uploaded_url: str, category: str, usage: str) -> dict:
    return {
        "Type": "Url",
        "Category": category,
        "Url": uploaded_url,
        "Usage": usage,
    }


def _request(
    model_version,
    prompt,
    resolution,
    aspect_ratio,
    duration,
    negative_prompt,
    enhance_prompt,
    seed,
    session_id,
    super_resolution="Disabled",
    audio_generation="Enabled",
) -> WanVideoRequest:
    return WanVideoRequest(
        model_version=str(model_version),
        prompt=str(prompt or ""),
        resolution=str(resolution),
        aspect_ratio=str(aspect_ratio),
        duration=int(duration),
        session_id=session_id,
        negative_prompt=str(negative_prompt or ""),
        enhance_prompt=str(enhance_prompt or "Disabled"),
        seed=None if seed is None or int(seed) < 0 else int(seed),
        super_resolution=str(super_resolution or "Disabled"),
        audio_generation=str(audio_generation or "Enabled"),
    )


def _cleanup(oss: OssClient, object_keys: list[str]) -> None:
    for object_key in object_keys:
        try:
            oss.delete(object_key)
        except Exception as exc:
            print(f"[{NODE_PREFIX}] OSS cleanup warning for {object_key}: {exc}")


def _generate(request: WanVideoRequest, media: list[tuple[MediaBlob, str, str]], *, prompt_required: bool):
    data = load_json_config()
    provider = load_provider(data)
    if provider == "bailian":
        api_config = load_bailian_config(data)
        client_type = BailianClient
        result_parser = bailian_result
        bailian_payload(request)
        bailian_validate_media(
            [(item.get("Category"), item.get("Usage")) for item in request.file_infos]
            + [(category, usage) for _, category, usage in media]
        )
    elif provider == "opc":
        api_config = load_opc_config(data)
        client_type = OpcClient
        result_parser = opc_result
        opc_payload(request)
        opc_validate_media(
            [(item.get("Category"), item.get("Usage")) for item in request.file_infos]
            + [(category, usage) for _, category, usage in media]
        )
    elif provider == "kuaizi":
        api_config = load_kuaizi_config(data)
        client_type = KuaiziClient
        result_parser = kuaizi_result
        kuaizi_payload(request)
    elif provider == "vapeur":
        api_config = load_vapeur_config(data)
        client_type = VapeurClient
        result_parser = vapeur_result
        vapeur_payload(api_config, request)
    else:
        api_config = load_tencent_config(data)
        client_type = TencentVodClient
        result_parser = video_result

    # Account Manager may own this call: answer before touching any media so a
    # resumed prompt never re-uploads its reference images.
    hook = _workflow_hook()
    if hook is not None:
        replayed = _hook_call(hook, "replay")
        if replayed is not None:
            return replayed

    _archive_media(media)
    if not media:
        if hook is not None:
            handed = _hook_call(hook, "submit", request, [], prompt_required=prompt_required)
            if handed is not None:
                return handed
        with client_type(api_config) as client:
            submission = client.create_video(request, prompt_required=prompt_required)
            task = client.wait_for_task(submission.task_id)
            return result_parser(task, submission)

    oss_config = load_oss_config(data)
    if oss_config.signed_url_expires < api_config.max_wait_seconds + 600:
        raise ValueError(
            "oss_signed_url_expires must be at least the provider max_wait_seconds + 600 seconds."
        )
    if hook is not None:
        handed = _hook_call(hook, "submit", request, media, prompt_required=prompt_required)
        if handed is not None:
            return handed

    object_keys: list[str] = []
    submission: TaskSubmission | None = None
    terminal = False
    submission_uncertain = False
    with OssClient(oss_config) as oss:
        try:
            for index, (blob, category, usage) in enumerate(media, start=1):
                object_key = _object_key(oss_config.prefix, request.session_id, blob.extension)
                try:
                    uploaded = oss.upload(object_key, blob, timeout=api_config.request_timeout)
                except Exception as exc:
                    raise RuntimeError(f"OSS {category} upload {index} failed: {exc}") from exc
                object_keys.append(uploaded.object_key)
                request.file_infos.append(_file_info(uploaded.url, category, usage))

            with client_type(api_config) as client:
                submission = client.create_video(request, prompt_required=prompt_required)
                try:
                    task = client.wait_for_task(submission.task_id)
                    terminal = True
                except (TencentVodTaskError, VapeurTaskError, KuaiziTaskError, OpcTaskError) as exc:
                    terminal = exc.terminal
                    raise
                return result_parser(task, submission)
        except (VapeurSubmissionUncertain, KuaiziSubmissionUncertain, OpcSubmissionUncertain):
            submission_uncertain = True
            raise
        finally:
            if oss_config.cleanup_after_task and not submission_uncertain and (submission is None or terminal):
                _cleanup(oss, object_keys)


def _common_required(*, aspect_ratio: bool) -> dict:
    required = {
        "model_version": (MODEL_VERSIONS, {"default": "3.0"}),
        "prompt": ("STRING", {"multiline": True, "default": ""}),
        "resolution": (RESOLUTIONS, {"default": "720P"}),
    }
    if aspect_ratio:
        required["aspect_ratio"] = (ASPECT_RATIOS, {"default": "16:9"})
    required["duration"] = (DURATIONS, {"default": 5})
    return required


def _common_optional() -> dict:
    return {
        "negative_prompt": ("STRING", {"multiline": True, "default": ""}),
        "enhance_prompt": (["Disabled", "Enabled"], {"default": "Disabled"}),
        "seed": ("INT", {"default": -1, "min": -1, "max": 2147483647, "step": 1}),
        "super_resolution": (SUPER_RESOLUTIONS, {"default": "Disabled"}),
        "audio_generation": (AUDIO_GENERATION_OPTIONS, {"default": "Enabled"}),
    }


class WanTextToVideo:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": _common_required(aspect_ratio=True), "optional": _common_optional()}

    RETURN_TYPES = ("STRING", "STRING", "STRING")
    RETURN_NAMES = ("video_url", "video_id", "task_id")
    FUNCTION = "generate"
    CATEGORY = NODE_CATEGORY

    def generate(
        self,
        model_version,
        prompt,
        resolution,
        aspect_ratio,
        duration,
        negative_prompt="",
        enhance_prompt="Disabled",
        seed=-1,
        super_resolution="Disabled",
        audio_generation="Enabled",
    ):
        request = _request(
            model_version, prompt, resolution, aspect_ratio, duration,
            negative_prompt, enhance_prompt, seed, _session_id(), super_resolution,
            audio_generation,
        )
        result = _generate(request, [], prompt_required=True)
        return (result.video_url, result.video_id, result.task_id)


def _image_blobs(image, dynprompt, unique_id, name, maximum):
    if image is not None:
        return image_batch_to_blobs(image, maximum=maximum)
    files = image_input_files(dynprompt, unique_id, name)
    if files is not None:
        return image_files_to_blobs(files, maximum=maximum)
    if dynprompt is not None and name in dynprompt.get_node(unique_id)["inputs"]:
        raise ValueError("Reference image changed before upload; run the workflow again.")
    return []


class WanFrameToVideo:
    @classmethod
    def INPUT_TYPES(cls):
        optional = _common_optional()
        optional.update({"first_frame": ("IMAGE", {"lazy": True}), "last_frame": ("IMAGE", {"lazy": True})})
        return {"required": _common_required(aspect_ratio=False), "optional": optional,
                "hidden": {"dynprompt": "DYNPROMPT", "unique_id": "UNIQUE_ID"}}

    RETURN_TYPES = ("STRING", "STRING", "STRING")
    RETURN_NAMES = ("video_url", "video_id", "task_id")
    FUNCTION = "generate"
    CATEGORY = NODE_CATEGORY

    def check_lazy_status(self, dynprompt=None, unique_id=None, **kwargs):
        images = {name: kwargs[name] for name in ("first_frame", "last_frame") if name in kwargs}
        return required_image_inputs(dynprompt, unique_id, images)

    def generate(
        self,
        model_version,
        prompt,
        resolution,
        duration,
        negative_prompt="",
        enhance_prompt="Disabled",
        seed=-1,
        super_resolution="Disabled",
        audio_generation="Enabled",
        first_frame=None,
        last_frame=None,
        dynprompt=None,
        unique_id=None,
    ):
        first = _image_blobs(first_frame, dynprompt, unique_id, "first_frame", 1)
        last = _image_blobs(last_frame, dynprompt, unique_id, "last_frame", 1)
        if not first and not last:
            raise ValueError("Connect first_frame, last_frame, or both.")
        media = ([(blob, "Image", "FirstFrame") for blob in first]
                 + [(blob, "Image", "LastFrame") for blob in last])
        request = _request(
            model_version, prompt, resolution, "adaptive", duration,
            negative_prompt, enhance_prompt, seed, _session_id(), super_resolution,
            audio_generation,
        )
        result = _generate(request, media, prompt_required=False)
        return (result.video_url, result.video_id, result.task_id)


class WanReferenceToVideo:
    @classmethod
    def INPUT_TYPES(cls):
        optional = _common_optional()
        optional["reference_images"] = ("IMAGE", {"lazy": True})
        optional.update({f"reference_video_{index}": ("VIDEO",) for index in range(1, 6)})
        optional.update({f"reference_audio_{index}": ("AUDIO",) for index in range(1, 6)})
        optional["reference_file_url"] = ("STRING", {"default": "", "tooltip": "OPC/Bailian: public document URL; requires enhance_prompt Enabled."})
        optional["reference_link_url"] = ("STRING", {"default": "", "tooltip": "OPC/Bailian: public webpage URL; requires enhance_prompt Enabled."})
        return {"required": _common_required(aspect_ratio=True), "optional": optional,
                "hidden": {"dynprompt": "DYNPROMPT", "unique_id": "UNIQUE_ID"}}

    RETURN_TYPES = ("STRING", "STRING", "STRING")
    RETURN_NAMES = ("video_url", "video_id", "task_id")
    FUNCTION = "generate"
    CATEGORY = NODE_CATEGORY

    def check_lazy_status(self, dynprompt=None, unique_id=None, **kwargs):
        images = {name: kwargs[name] for name in ("reference_images",) if name in kwargs}
        return required_image_inputs(dynprompt, unique_id, images)

    def generate(
        self,
        model_version,
        prompt,
        resolution,
        aspect_ratio,
        duration,
        negative_prompt="",
        enhance_prompt="Disabled",
        seed=-1,
        super_resolution="Disabled",
        audio_generation="Enabled",
        reference_images=None,
        dynprompt=None,
        unique_id=None,
        **kwargs,
    ):
        image_blobs = _image_blobs(reference_images, dynprompt, unique_id, "reference_images", 10)
        video_inputs = [kwargs.get(f"reference_video_{index}") for index in range(1, 6)]
        audio_inputs = [kwargs.get(f"reference_audio_{index}") for index in range(1, 6)]
        video_blobs = [video_to_blob(item) for item in video_inputs if item is not None]
        audio_blobs = [audio_to_blob(item) for item in audio_inputs if item is not None]
        file_url = str(kwargs.get("reference_file_url") or "").strip()
        link_url = str(kwargs.get("reference_link_url") or "").strip()
        if file_url or link_url or (audio_blobs and not image_blobs and not video_blobs):
            if load_provider(load_json_config()) not in {"opc", "bailian"}:
                raise ValueError("File/link inputs and audio-only reference mode currently require provider opc or bailian.")
        if not image_blobs and not video_blobs and not audio_blobs and not file_url and not link_url:
            raise ValueError("Reference mode requires at least one image, video, audio, file, or link.")
        video_duration = sum(blob.duration or 0 for blob in video_blobs)
        audio_duration = sum(blob.duration or 0 for blob in audio_blobs)
        if video_duration > 15:
            raise ValueError("Reference video total duration must not exceed 15 seconds.")
        if audio_duration > 15:
            raise ValueError("Reference audio total duration must not exceed 15 seconds.")
        if video_blobs and video_duration + int(duration) > 30:
            raise ValueError("Reference video total duration plus output duration must not exceed 30 seconds.")
        media = (
            [(blob, "Image", "Reference") for blob in image_blobs]
            + [(blob, "Video", "Reference") for blob in video_blobs]
            + [(blob, "Audio", "Reference") for blob in audio_blobs]
        )
        request = _request(
            model_version, prompt, resolution, aspect_ratio, duration,
            negative_prompt, enhance_prompt, seed, _session_id(), super_resolution,
            audio_generation,
        )
        for url in (file_url, link_url):
            if url.startswith(('https://','http://')):
                _archive_reference(url)
        if file_url:
            request.file_infos.append(_file_info(file_url, "File", "Reference"))
        if link_url:
            request.file_infos.append(_file_info(link_url, "Link", "Reference"))
        result = _generate(request, media, prompt_required=False)
        return (result.video_url, result.video_id, result.task_id)


class WanQueryTask:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "task_id": ("STRING", {"default": ""}),
                "wait_for_completion": ("BOOLEAN", {"default": True}),
            }
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING", "STRING", "STRING")
    RETURN_NAMES = ("status", "video_url", "video_id", "task_id", "result_json")
    FUNCTION = "query"
    CATEGORY = NODE_CATEGORY

    def query(self, task_id, wait_for_completion=True):
        task_id = str(task_id or "").strip()
        if not task_id:
            raise ValueError("task_id is required.")
        data = load_json_config()
        provider = load_provider(data)
        if provider in {"vapeur", "kuaizi", "opc", "bailian"}:
            client_type, config_loader, result_parser = {
                "vapeur": (VapeurClient, load_vapeur_config, vapeur_result),
                "kuaizi": (KuaiziClient, load_kuaizi_config, kuaizi_result),
                "opc": (OpcClient, load_opc_config, opc_result),
                "bailian": (BailianClient, load_bailian_config, bailian_result),
            }[provider]
            api_config = config_loader(data)
            with client_type(api_config) as client:
                detail = client.wait_for_task(task_id) if wait_for_completion else client.describe_task(task_id)
                status = client.check_task(detail, task_id)
                output = detail.get("output") or {}
                url = str(output.get("video_url") or "")
                if status == "SUCCEEDED":
                    url = result_parser(detail, TaskSubmission(task_id, str(detail.get("request_id") or ""))).video_url
                result_json = json.dumps(sanitize_task(detail), ensure_ascii=False, separators=(",", ":"))
                return (status, url, task_id if url else "", task_id, result_json)
        config = load_tencent_config(data)
        with TencentVodClient(config) as client:
            if wait_for_completion:
                task = client.wait_for_task(task_id)
            else:
                detail = client.describe_task(task_id)
                task = client.extract_task(detail)
                if task is None:
                    raise RuntimeError(f"Tencent VOD task {task_id} returned no task details.")
                error = task_error(task)
                task_status = client.status(task)
                if task_status in FAILED_STATUSES or (task_status in TERMINAL_STATUSES and error):
                    raise TencentVodTaskError(
                        f"Tencent VOD task {task_id} failed with status={task_status}: {error or '-'}",
                        task_id,
                        True,
                    )
            status = client.status(task)
        output = task.get("Output") or {}
        file_infos = output.get("FileInfos") or []
        first = next(
            (item for item in file_infos if isinstance(item, dict) and (item.get("FileUrl") or item.get("Url"))),
            {},
        )
        video_url = str(first.get("FileUrl") or first.get("Url") or "")
        video_id = str(first.get("FileId") or first.get("VideoId") or "")
        result_json = json.dumps(sanitize_task(task), ensure_ascii=False, separators=(",", ":"))
        return (status, video_url, video_id, task_id, result_json)


def _saved_result(filename, subfolder, folder_type):
    return {"filename": filename, "subfolder": subfolder, "type": folder_type}


def _local_media_url(filename, subfolder, folder_type):
    return "/view?" + urllib.parse.urlencode({
        "filename": filename,
        "subfolder": subfolder,
        "type": folder_type,
    })


def _publish_video(temporary: str, folder: str, filename: str, counter: int) -> tuple[str, str]:
    """Move a finished download to the first free ``<name>_<counter>_.mp4``.

    Several workers share one output folder and compute the counter from the
    files present, so two downloads can pick the same name at the same time.
    The name is claimed with an exclusive create before the move, so one
    prompt's video can never replace another's.
    """
    while True:
        file = f"{filename}_{counter:05}_.mp4"
        path = os.path.join(folder, file)
        try:
            os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        except FileExistsError:
            counter += 1
            continue
        try:
            os.replace(temporary, path)
        except BaseException:
            os.remove(path)
            raise
        return file, path


DOWNLOAD_DELAYS = (2, 5, 10)
_RETRYABLE_HTTP = {408, 425, 429, 500, 502, 503, 504}
_EXPIRED_HTTP = {401, 403, 404, 410}


class DownloadInterrupted(RuntimeError):
    """A recoverable transfer failure, without the signed URL."""


def _check_interrupt():
    manager = sys.modules.get("comfy.model_management")
    if manager is not None:
        manager.throw_exception_if_processing_interrupted()


class _VideoTransfer:
    def __init__(self, url, path, hook):
        self.url = url
        self.path = path
        self.hook = hook
        self.size = 0
        self.validator = None
        self.total = None

    def discard(self):
        if os.path.exists(self.path):
            os.remove(self.path)
        if self.hook is not None and self.size:
            self.hook.downloaded(-self.size)
        self.size = 0
        self.validator = self.total = None

    def receive(self):
        headers = {"Accept-Encoding": "identity"}
        if self.size and self.validator:
            headers.update({"Range": f"bytes={self.size}-", "If-Range": self.validator})
        with requests.get(self.url, headers=headers, stream=True, timeout=(30, 600)) as response:
            status = response.status_code
            if status == 416 and "Range" in headers:
                self.discard()
                raise DownloadInterrupted("HTTP 416")
            response.raise_for_status()
            if status not in (200, 206):
                raise RuntimeError(f"Unexpected video HTTP status {status}")
            content_type = response.headers.get("Content-Type", "").lower()
            if content_type.startswith(("text/", "application/json", "application/xml")):
                raise RuntimeError("Download returned a document instead of a video")
            etag = response.headers.get("ETag")
            validator = etag if etag and not etag.startswith("W/") else response.headers.get("Last-Modified")
            if status == 206:
                match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
                if not match or "Range" not in headers:
                    self.discard()
                    raise DownloadInterrupted("Invalid Content-Range")
                start, end, total = map(int, match.groups())
                if (start != self.size or end != total - 1 or start > end
                        or self.total not in (None, total) or validator != self.validator):
                    self.discard()
                    raise DownloadInterrupted("Range or video identity changed")
                self.total = total
            else:
                # A server ignoring Range or rejecting If-Range returns a fresh 200.
                self.discard()
                self.validator = validator
                length = response.headers.get("Content-Length")
                if length is not None and not length.isdecimal():
                    raise DownloadInterrupted("Invalid video Content-Length")
                self.total = int(length) if length is not None else None
            if response.headers.get("Content-Encoding", "identity").lower() != "identity":
                raise RuntimeError("Unexpected video content encoding")
            with open(self.path, "ab" if self.size else "xb") as handle:
                for chunk in response.iter_content(chunk_size=8 * 1024 * 1024):
                    _check_interrupt()
                    if not chunk:
                        continue
                    if self.hook is not None:
                        self.hook.before_download(len(chunk))
                    handle.write(chunk)
                    if self.hook is not None:
                        self.hook.downloaded(len(chunk))
                    self.size += len(chunk)
            if not self.size or (self.total is not None and self.size != self.total):
                raise DownloadInterrupted("Incomplete video download")

    def run(self):
        refreshed = False
        for attempt in range(len(DOWNLOAD_DELAYS) + 1):
            _check_interrupt()
            try:
                self.receive()
                return
            except requests.HTTPError as exc:
                status = exc.response.status_code if exc.response is not None else None
                reason = f"HTTP {status}"
                if status in _EXPIRED_HTTP and not refreshed:
                    refreshed = True
                    fresh = _hook_call(self.hook, "refresh_video_url", self.url)
                    if not fresh or fresh == self.url:
                        raise RuntimeError(reason + "; no fresh video URL available") from None
                    self.url = fresh
                    self.discard()
                elif status not in _RETRYABLE_HTTP:
                    raise RuntimeError(reason) from None
            except (requests.Timeout, requests.ConnectionError, requests.exceptions.ChunkedEncodingError,
                    DownloadInterrupted) as exc:
                reason = str(exc) if isinstance(exc, DownloadInterrupted) else type(exc).__name__
            except requests.RequestException as exc:
                raise RuntimeError(type(exc).__name__) from None
            if attempt == len(DOWNLOAD_DELAYS):
                raise DownloadInterrupted(f"{reason} after {attempt + 1} download attempts")
            delay = DOWNLOAD_DELAYS[attempt]
            logging.warning("Wan video download %s, retrying in %ss (%d bytes received)", reason, delay, self.size)
            for _ in range(delay):
                _check_interrupt()
                time.sleep(1)


class WanPreviewVideo:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"video_url": ("STRING", {"forceInput": True})}}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("file_path",)
    OUTPUT_NODE = True
    FUNCTION = "download"
    CATEGORY = NODE_CATEGORY

    def download(self, video_url):
        video_url = str(video_url or "").strip()
        if not video_url:
            raise ValueError("video_url is empty; query the task_id to recover the result.")
        output_dir = folder_paths.get_output_directory()
        full_output_folder, filename, counter, subfolder, _ = folder_paths.get_save_image_path(
            DEFAULT_VIDEO_FILENAME_PREFIX,
            output_dir,
        )
        os.makedirs(full_output_folder, exist_ok=True)
        # Unique per download: several workers share the output folder and can
        # compute the same counter at the same moment.
        temporary = os.path.join(full_output_folder, f"{filename}_{counter:05}_.{uuid.uuid4().hex}.part")
        hook = _workflow_hook()
        transfer = _VideoTransfer(video_url, temporary, hook)
        try:
            transfer.run()
            file, file_path = _publish_video(temporary, full_output_folder, filename, counter)
        except BaseException as exc:
            transfer.discard()
            if isinstance(exc, DownloadInterrupted):
                pending = _hook_call(hook, "defer_video_download", transfer.url)
                if pending is not None:
                    return pending
            if not isinstance(exc, (RuntimeError, OSError)):
                raise
            raise RuntimeError(f"Video download failed: {exc}. Query the task_id and retry.") from exc
        preview_url = _local_media_url(file, subfolder, "output")
        return {
            "ui": {
                "images": [_saved_result(file, subfolder, "output")],
                "video_url": [preview_url],
                "animated": (True,),
            },
            "result": (file_path,),
        }


NODE_CLASS_MAPPINGS = {
    f"{NODE_PREFIX} Text To Video": WanTextToVideo,
    f"{NODE_PREFIX} Frame To Video": WanFrameToVideo,
    f"{NODE_PREFIX} Reference To Video": WanReferenceToVideo,
    f"{NODE_PREFIX} Query Task": WanQueryTask,
    f"{NODE_PREFIX} Preview Video": WanPreviewVideo,
}

NODE_DISPLAY_NAME_MAPPINGS = {key: key for key in NODE_CLASS_MAPPINGS}
