"""Offline tests for BONES-SEED extraction and verification using a tiny synthetic archive."""
import hashlib
import io
import json
import tarfile
import tempfile
import unittest
from pathlib import Path

from motion_generator import bones_seed

BVH_A = b'HIERARCHY\nROOT Root\n{\n}\nMOTION\nFrames: 1\nFrame Time: 0.008333\n0\n'
BVH_B = b'HIERARCHY\nROOT Root\n{\n}\nMOTION\nFrames: 1\nFrame Time: 0.008333\n1\n'


def make_archive(path, files):
    with tarfile.open(path, 'w:gz') as archive:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))


class ExtractTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.folder = self.root / 'bones_seed'
        self.folder.mkdir()
        self.license = self.folder / 'LICENSE.md'
        self.license.write_text('license')
        self.files = {'soma_uniform/bvh/1/a.bvh': BVH_A, 'soma_uniform/bvh/2/b.bvh': BVH_B}
        self.members = {name: {} for name in self.files}
        self.archive = self.root / 'archive.tar.gz'
        make_archive(self.archive, self.files)

    def tearDown(self):
        self.tmp.cleanup()

    def extract(self):
        return bones_seed.extract(self.archive, self.folder, self.members, self.license,
                                  root=self.root, archive_sha256='test')

    def test_extract_writes_files_sidecars_and_index(self):
        index = self.extract()
        records = [json.loads(line) for line in index.read_text().splitlines()]
        self.assertEqual([r['source'] for r in records], ['bones_seed/a.bvh', 'bones_seed/b.bvh'])
        self.assertEqual((self.folder / 'a.bvh').read_bytes(), BVH_A)
        sidecar = json.loads((self.folder / 'a.source.json').read_text())
        self.assertEqual(sidecar['sha256'], hashlib.sha256(BVH_A).hexdigest())
        self.assertEqual(sidecar['license_file'], 'bones_seed/LICENSE.md')
        self.assertEqual(bones_seed.verify(self.folder, root=self.root), 2)

    def test_rerun_is_idempotent(self):
        first = self.extract().read_text()
        self.assertEqual(self.extract().read_text(), first)

    def test_existing_different_file_is_not_overwritten(self):
        (self.folder / 'a.bvh').write_bytes(BVH_B)
        with self.assertRaises(FileExistsError):
            self.extract()
        self.assertEqual((self.folder / 'a.bvh').read_bytes(), BVH_B)

    def test_missing_member_fails_without_index(self):
        self.members['soma_uniform/bvh/3/c.bvh'] = {}
        with self.assertRaises(ValueError):
            self.extract()
        self.assertFalse((self.folder / bones_seed.INDEX_NAME).exists())

    def test_unexpected_member_fails(self):
        del self.members['soma_uniform/bvh/2/b.bvh']
        with self.assertRaises(ValueError):
            self.extract()

    def test_verify_detects_corruption(self):
        self.extract()
        (self.folder / 'b.bvh').write_bytes(BVH_A)
        with self.assertRaises(ValueError):
            bones_seed.verify(self.folder, root=self.root)


class MetadataTest(unittest.TestCase):
    def test_duplicate_filenames_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / 'meta.csv'
            csv_path.write_text('move_soma_uniform_path\nx/1/a.bvh\nx/2/a.bvh\n')
            with self.assertRaises(ValueError):
                bones_seed.read_members(csv_path)


if __name__ == '__main__':
    unittest.main()
