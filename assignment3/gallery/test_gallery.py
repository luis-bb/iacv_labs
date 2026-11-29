import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from gallery import ai_model, manage


def vector(index):
    result = np.zeros(512, dtype=np.float32)
    result[index] = 1
    return result


class GalleryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        for attr, name in [
            ("STAGING_DIR", "staging"),
            ("IMAGES_DIR", "images"),
            ("EMBEDDINGS_DIR", "embeddings"),
            ("STATUS_FILE", "status.json"),
        ]:
            p = patch.object(manage, attr, root / name)
            p.start()
            self.addCleanup(p.stop)

    def test_enrollment_and_matching(self):
        manage.STAGING_DIR.mkdir()
        (manage.STAGING_DIR / "face.jpg").write_bytes(b"photo")
        with patch.object(manage, "extract", return_value=vector(0) * 2):
            self.assertEqual(manage.add_bunch("Jane_Doe"), 1)

        self.assertTrue((manage.IMAGES_DIR / "1_Jane_Doe.jpg").exists())
        self.assertEqual(json.loads(manage.STATUS_FILE.read_text()), {"Jane_Doe": 1})
        self.assertEqual(manage.retrieve(vector(0), threshold=0.8), "Jane_Doe")
        self.assertIsNone(manage.retrieve(vector(1), threshold=0.8))

    def test_votes_use_only_top_k_and_threshold(self):
        manage.EMBEDDINGS_DIR.mkdir()
        np.save(manage.EMBEDDINGS_DIR / "1_A.npy", vector(0))
        np.save(manage.EMBEDDINGS_DIR / "1_B.npy", vector(0) * 0.9 + vector(1) * 0.1)
        np.save(manage.EMBEDDINGS_DIR / "2_B.npy", vector(0) * 0.8 + vector(1) * 0.2)
        self.assertEqual(manage.retrieve(vector(0), threshold=0.9, k=1), "A")
        self.assertEqual(manage.retrieve(vector(0), threshold=0.9, k=3), "B")
        self.assertEqual(manage.retrieve(vector(0), threshold=0.999, k=3), "A")

    def test_errors_and_empty_gallery(self):
        self.assertIsNone(manage.retrieve(vector(0), threshold=0.5))
        with self.assertRaises(ValueError):
            manage.retrieve(np.zeros(512), threshold=0.5)
        with self.assertRaises(ValueError):
            manage.retrieve(vector(0), threshold=2)
        with self.assertRaises(ValueError):
            manage.add_bunch("../name")

    def test_failed_image_leaves_previous_enrollment_recorded(self):
        manage.STAGING_DIR.mkdir()
        (manage.STAGING_DIR / "1.jpg").write_bytes(b"photo")
        (manage.STAGING_DIR / "2.jpg").write_bytes(b"photo")
        with patch.object(manage, "extract", side_effect=[vector(0), ValueError("no face")]):
            with self.assertRaisesRegex(ValueError, "no face"):
                manage.add_bunch("Jane")
        self.assertEqual(json.loads(manage.STATUS_FILE.read_text()), {"Jane": 1})
        self.assertTrue((manage.STAGING_DIR / "2.jpg").exists())

    def test_extract_requires_one_face(self):
        with patch.object(ai_model.cv2, "imread", return_value=np.zeros((4, 4, 3))):
            with patch.object(ai_model, "extract_faces", return_value=[]):
                with self.assertRaisesRegex(ValueError, "found 0"):
                    ai_model.extract("photo.jpg")
            with patch.object(ai_model, "extract_faces", return_value=[(None, vector(0))] * 2):
                with self.assertRaisesRegex(ValueError, "found 2"):
                    ai_model.extract("photo.jpg")

    def test_identify_multiple_faces(self):
        with patch.object(manage, "extract_faces", return_value=[("box1", vector(0)), ("box2", vector(1))]):
            with patch.object(manage, "retrieve", side_effect=["Jane", None]) as retrieve:
                self.assertEqual(
                    manage.identify_faces("frame", threshold=0.7),
                    [("box1", "Jane"), ("box2", None)],
                )
                self.assertEqual(retrieve.call_count, 2)


if __name__ == "__main__":
    unittest.main()
