import json
from types import SimpleNamespace

import cv2
import numpy as np

from edge.pi_edge import _detection_payload, _draw_annotations, _encode_preview
from shoplift_iot.capture.source import VideoSource


def test_video_source_requests_camera_resolution():
    class _FakeCapture:
        def __init__(self, source):
            self.properties = {
                cv2.CAP_PROP_FRAME_WIDTH: 1280,
                cv2.CAP_PROP_FRAME_HEIGHT: 720,
                cv2.CAP_PROP_FPS: 15,
            }

        def isOpened(self):
            return True

        def set(self, prop, value):
            self.properties[prop] = value
            return True

        def get(self, prop):
            return self.properties[prop]

        def release(self):
            pass

    with VideoSource(0, resolution=(640, 480), capture_factory=_FakeCapture) as source:
        assert (source.width, source.height) == (640, 480)


def test_detection_payload_normalizes_and_clips_boxes():
    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    poses = [
        SimpleNamespace(
            track_id=7,
            bbox_xywh=np.array([100.0, 50.0, 40.0, 20.0]),
            score=0.93,
        ),
        SimpleNamespace(
            track_id=8,
            bbox_xywh=np.array([5.0, 5.0, 20.0, 20.0]),
            score=0.81,
        ),
    ]

    detections = json.loads(_detection_payload(frame, poses))

    assert detections == [
        {"track_id": 7, "box": [0.4, 0.4, 0.6, 0.6], "score": 0.93},
        {"track_id": 8, "box": [0.0, 0.0, 0.075, 0.15], "score": 0.81},
    ]


def test_draw_annotations_burns_boxes_into_pixels():
    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    poses = [
        SimpleNamespace(
            track_id=7,
            bbox_xywh=np.array([100.0, 50.0, 40.0, 20.0]),
            score=0.93,
        ),
    ]

    annotated = _draw_annotations(frame, poses)
    assert annotated.shape == frame.shape
    # Pixel values should be changed (green color 64, 220, 100 present)
    assert np.any(annotated > 0)
    # Original frame must not be mutated
    assert np.all(frame == 0)


def test_encode_preview_returns_valid_jpeg():
    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    poses = [
        SimpleNamespace(
            track_id=7,
            bbox_xywh=np.array([100.0, 50.0, 40.0, 20.0]),
            score=0.93,
        ),
    ]

    jpeg_bytes = _encode_preview(frame, poses, max_width=640)
    assert isinstance(jpeg_bytes, bytes)
    assert len(jpeg_bytes) > 0
    decoded = cv2.imdecode(np.frombuffer(jpeg_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None
    assert np.any(decoded > 0)
