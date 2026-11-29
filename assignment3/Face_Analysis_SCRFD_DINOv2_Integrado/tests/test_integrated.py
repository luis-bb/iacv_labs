import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from face_analysis_webcam import RuntimeState, analyse_frame, format_labels, default_gallery_dir
from identity_gallery import GalleryMatcher
from scrfd_detector import FaceDetection


def vector(i):
    arr = np.zeros(512, dtype=np.float32)
    arr[i] = 1
    return arr


def face(i, crop=True, embedding=True):
    return FaceDetection(
        bbox=(20+i*180, 90, 130+i*180, 225), confidence=.96,
        landmarks=np.array([[30, 120], [100, 120], [70, 150], [40, 180], [90, 180]],dtype=float),
        crop_bgr=np.zeros((112,112,3), dtype=np.uint8) if crop else None,
        aligned=True, embedding=vector(i) if embedding else None,
    )


class FakeDetector:
    def __init__(self, faces):
        self.faces = faces
        self.n = 0
    def get(self, frame):
        self.n += 1
        return self.faces


class FakeFER:
    def __init__(self):self.calls=[]
    def predict_batch(self, images, top_k=1):
        self.calls.append(len(images))
        return [[{"expression":"happy", "probability":.94}] for _ in images]


class FakeAgeGender:
    def __init__(self):self.calls=[]
    def predict_batch(self, images):
        self.calls.append(len(images))
        return [{"age_years":25.4, "age_range":"20-29", "gender_label":"male",
                 "gender_confidence":.91} for _ in images]


class PipelineTests(unittest.TestCase):
    def test_batch_multi_face(self):
        fr=np.zeros((480,640,3),dtype=np.uint8)
        det=FakeDetector([face(0),face(1)])
        fer=FakeFER();ag=FakeAgeGender()
        with tempfile.TemporaryDirectory() as d:
            base=Path(d)
            np.save(base/'1_A.npy',vector(0))
            np.save(base/'1_B.npy',vector(1))
            gal=GalleryMatcher(base,.8)
            out, faces, metrics=analyse_frame(fr,det,fer,ag,gal)
        self.assertEqual(len(faces),2)
        self.assertEqual(fer.calls,[2]);self.assertEqual(ag.calls,[2])
        self.assertEqual(det.n,1)
        self.assertEqual(metrics['n_analysed'],2)
        self.assertTrue(np.any(out != fr))

    def test_age_and_gender_one_forward_even_when_only_one_enabled(self):
        fr=np.zeros((480,640,3),dtype=np.uint8)
        ag=FakeAgeGender(); state=RuntimeState(age_enabled=False,gender_enabled=True,
                                                expression_enabled=False,identity_enabled=False)
        analyse_frame(fr,FakeDetector([face(0)]),None,ag,None,state)
        self.assertEqual(ag.calls,[1])

    def test_no_faces_no_calls(self):
        fr=np.zeros((250,250,3),dtype=np.uint8)
        fer=FakeFER();ag=FakeAgeGender()
        out, faces, metrics=analyse_frame(fr,FakeDetector([]),fer,ag)
        self.assertFalse(faces)
        self.assertFalse(fer.calls)
        self.assertFalse(ag.calls)

    def test_skipped_no_stale_outputs(self):
        fr=np.zeros((240,240,3),dtype=np.uint8)
        fer=FakeFER();ag=FakeAgeGender()
        out, faces, m=analyse_frame(fr,FakeDetector([face(0)]),fer,ag,analysis_this_frame=False)
        self.assertFalse(fer.calls);self.assertFalse(ag.calls)
        self.assertEqual(m['n_analysed'],0)

    def test_unknown(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            np.save(root/'1_A.npy',vector(0))
            g=GalleryMatcher(root,threshold=.75)
            self.assertEqual(g.match(vector(1))['name'],'Unknown')
            self.assertEqual(g.match(vector(0))['name'],'A')
            self.assertEqual(g.match(None)['name'],'Unknown')
            self.assertLess(g.match(vector(1))['similarity'],.75)

    def test_gallery_reload(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            g=GalleryMatcher(root,.8)
            self.assertEqual(g.match(vector(0))['name'],'Unknown')
            np.save(root/'1_Person.npy',vector(0))
            self.assertEqual(g.reload(),(1,1))
            self.assertEqual(g.match(vector(0))['name'],'Person')
            (root/'1_Person.npy').unlink()
            self.assertEqual(g.reload(),(0,0))

    def test_gallery_rejects_non_normalized_and_bad_shape(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            np.save(root/'1_A.npy',np.ones(123,dtype=np.float32))
            with self.assertRaises(ValueError): GalleryMatcher(root,.5)

    def test_format_uses_probability_not_identity_as_probability(self):
        lines=format_labels(face(0),expression=[{"expression":"happy","probability":.9}],
                            attributes={"age_years":30.5,"age_range":"30-39",
                                        "gender_label":"female","gender_confidence":.51},
                            identity={"name":"Unknown","similarity":.43},
                            expr_threshold=.5,gender_threshold=.6)
        self.assertTrue(any("Unknown" in l and "sim 0.43" in l for l in lines))
        self.assertTrue(any("uncertain" in l for l in lines))

    def test_no_id_match_for_too_small_face(self):
        fr=np.zeros((400,400,3),dtype=np.uint8)
        with tempfile.TemporaryDirectory() as d:
            np.save(Path(d)/'1_Example.npy',vector(0))
            g=GalleryMatcher(Path(d),.8)
            out,faces,m=analyse_frame(fr,FakeDetector([face(0,crop=False)]),identity_matcher=g)
        self.assertEqual(m['n_analysed'],0)

if __name__ == '__main__':unittest.main()

# Additional check: existing SCRFD get() makes ONE app.get() call and passes
# the recognition embedding from that same result through to gallery matching.
class DetectorRecognitionTests(unittest.TestCase):
    def test_recognition_embedding_from_same_detection_call(self):
        from scrfd_detector import SCRFDDetector
        det = SCRFDDetector.__new__(SCRFDDetector)
        det.include_recognition = True
        det.align_size = 112
        det.min_face_size = 48
        det.face_align = SimpleNamespace(norm_crop=lambda img, landmark, image_size: np.zeros((112,112,3), dtype=np.uint8))
        detected = SimpleNamespace(bbox=np.array([50,60,180,210]), det_score=.97,
                                   kps=np.array([[80,85],[130,85],[110,120],[85,160],[135,160]]),
                                   normed_embedding=vector(3))
        class FakeApp:
            def __init__(self): self.calls = 0
            def get(self, frame):
                self.calls += 1
                return [detected]
        det.app=FakeApp()
        faces=det.get(np.zeros((250,250,3),dtype=np.uint8))
        self.assertEqual(det.app.calls,1)
        self.assertEqual(len(faces),1)
        self.assertIsNotNone(faces[0].crop_bgr)
        np.testing.assert_array_equal(faces[0].embedding,vector(3))
