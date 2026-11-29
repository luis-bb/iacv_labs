"""Offline unit tests; do not require a webcam, InsightFace or Transformers."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import pytest
from scrfd_detector import FaceDetection
from face_analysis_webcam import (
    RuntimeState, analyse_frame, build_labels, parse_source, visualise_face
)
from attribute_plugins import format_attribute, check_plugin_results, PluginError


class FakeDetector:
    def __init__(self, count=2):
        self.count = count
    def get(self, img):
        return [FaceDetection(
            bbox=(12 + i*30, 20, 39 + i*30, 50),
            confidence=.95,
            landmarks=np.zeros((5, 2), dtype=np.float32),
            crop_bgr=np.full((112,112,3), (10,30,50), np.uint8),
            aligned=True
        ) for i in range(self.count)]


class FakeExpr:
    def __init__(self):
        self.calls=[]
    def predict_batch(self, crops, top_k):
        self.calls.append((len(crops),top_k))
        return [[{'expression':'happy','probability':.9}] for _ in crops]


def test_two_faces_are_aligned_and_classified_as_batch():
    frame=np.zeros((120, 160, 3),dtype=np.uint8)
    expr=FakeExpr()
    shown,faces,metrics=analyse_frame(frame,FakeDetector(2),expr_predictor=expr,
                                      top_k=1)
    assert len(faces)==2 and metrics['n_faces']==2
    assert expr.calls==[(2,1)]
    assert np.count_nonzero(shown) > 0
    assert np.count_nonzero(frame)==0  # overlay did not mutate raw frame


def test_no_faces_does_not_crash():
    frame=np.zeros((120, 160, 3),dtype=np.uint8)
    expr=FakeExpr()
    _,faces,metrics=analyse_frame(frame,FakeDetector(0),expr_predictor=expr)
    assert faces==[] and metrics['n_faces']==0 and expr.calls==[]


def test_disabled_expression_no_inference():
    frame=np.zeros((120, 160, 3),dtype=np.uint8)
    expr=FakeExpr()
    _,faces,_=analyse_frame(frame, FakeDetector(1), expr_predictor=expr,
                            state=RuntimeState(expression_enabled=False))
    assert len(faces)==1 and expr.calls==[]


def test_skipped_frame_does_not_reuse_predictions():
    frame=np.zeros((120, 160, 3),dtype=np.uint8)
    expr=FakeExpr()
    _,faces,_=analyse_frame(frame, FakeDetector(1), expr_predictor=expr,
                            analysis_this_frame=False)
    assert len(faces)==1 and expr.calls==[]


def test_low_confidence_is_uncertain():
    face=FakeDetector(1).get(np.zeros((120,160,3),np.uint8))[0]
    lines=build_labels(face, expression=[{'expression':'sad','probability':.25}])
    assert 'uncertain' in lines[-1]


def test_future_plugins_format_results():
    assert format_attribute('age',{'age_years':28.4})=='~28 years'
    assert format_attribute('gender',{'label':'x','confidence':.2})=='uncertain'
    assert parse_source('0')==0
    assert parse_source('some.mp4')=='some.mp4'
    assert len(check_plugin_results('age',[{'age_years':19}],1))==1
    with pytest.raises(PluginError):
        check_plugin_results('age',[],1)


def test_visual_overlay_near_border():
    frame=np.zeros((50,85,3),dtype=np.uint8)
    face=FaceDetection((0,0,45,40),.8,None,np.ones((10,10,3),np.uint8),True)
    visualise_face(frame,face,['SCRFD 80%','Expression: happy 83%'])
    assert np.count_nonzero(frame)>0
