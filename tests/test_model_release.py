"""Exercise clean extraction and path safety without downloading gigabytes."""
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from scripts import restore_custom_models as restore


class ModelReleaseTest(unittest.TestCase):
    def test_extract_and_verify(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            archive = root / 'model.zip'
            name = 'custom/verifier/config.json'
            payload = b'{"model_type":"xlm-roberta"}'
            with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED) as bundle:
                bundle.writestr(name, payload)
            spec = {'task': 'verifier', 'sha256': restore.sha256(archive),
                    'files': [{'path': name, 'bytes': len(payload),
                               'sha256': hashlib.sha256(payload).hexdigest()}]}
            with patch.object(restore, 'MODEL_ROOT', root / 'models'):
                restore.restore_one(spec, archive)
                self.assertEqual((root / 'models' / name).read_bytes(), payload)
                restore.restore_one(spec, archive)

    def test_rejects_archive_path_traversal(self):
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(restore, 'MODEL_ROOT', Path(folder) / 'models'):
                with self.assertRaises(ValueError):
                    restore.target_for('../outside.txt')


if __name__ == '__main__':
    unittest.main()
