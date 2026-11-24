"""Alibaba Cloud Bailian (DashScope native) Wan 3.0 provider.

Bailian speaks the same native Wan `model` / `input.media` / `parameters` protocol that
OPC forwards, so this reuses the OPC client with DashScope paths and model names.
"""
from __future__ import annotations

from .config import OpcConfig
from .models import TaskSubmission, VideoResult, WanVideoRequest
from .opc import (
    OpcClient,
    OpcError as BailianError,
    OpcSubmissionUncertain as BailianSubmissionUncertain,
    OpcTaskError as BailianTaskError,
    build_payload as _build_payload,
    validate_media as _validate_media,
    video_result as _video_result,
)

LABEL = "Bailian"
GENERATION_PATH = "/services/aigc/video-generation/video-synthesis"
TASK_PATH = "/tasks/"
MODELS = {"3.0": "wan3.0-video", "3.0-prime": "wan3.0-video-prime"}

__all__ = [
    "BailianClient", "BailianError", "BailianSubmissionUncertain", "BailianTaskError",
    "build_payload", "validate_media", "video_result",
]


class BailianClient(OpcClient):
    LABEL = LABEL
    GENERATION_PATH = GENERATION_PATH
    TASK_PATH = TASK_PATH
    MODELS = MODELS

    def __init__(self, config: OpcConfig):
        super().__init__(config)
        self.session.headers["X-DashScope-DataInspection"] = '{"input":"disable", "output":"disable"}'


def build_payload(request: WanVideoRequest) -> dict:
    return _build_payload(request, MODELS, LABEL)


def validate_media(categories: list[tuple[str, str]]) -> None:
    _validate_media(categories, LABEL)


def video_result(detail: dict, submission: TaskSubmission) -> VideoResult:
    return _video_result(detail, submission, LABEL)
