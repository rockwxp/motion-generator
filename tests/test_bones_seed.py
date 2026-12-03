"""Offline tests for BONES-SEED extraction and verification using a tiny synthetic archive."""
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
        self.folder = Path(self.tmp.name) / 'bones_seed'
        self.folder.mkdir()
        self.files = {'soma_uniform/bvh/1/a.bvh': BVH_A, 'soma_uniform/bvh/2/b.bvh': BVH_B}
        self.members = {name: {} for name in self.files}
        self.archive = bones_seed.archive_path(self.folder)
        self.archive.parent.mkdir()
        make_archive(self.archive, self.files)

    def tearDown(self):
        self.tmp.cleanup()

    def extract(self):
        return bones_seed.extract(self.archive, self.folder, self.members, archive_sha256='test')

    def test_layout_index_and_provenance(self):
        index = self.extract()
        records = [json.loads(line) for line in index.read_text().splitlines()]
        self.assertEqual([r['path'] for r in records], ['bvh/a.bvh', 'bvh/b.bvh'])
        self.assertEqual((self.folder / 'bvh/a.bvh').read_bytes(), BVH_A)
        self.assertEqual(sorted(p.name for p in self.folder.iterdir()),
                         ['archive', 'bvh', 'dataset_index.jsonl', 'provenance.json'])
        self.assertEqual(sorted(p.name for p in (self.folder / 'bvh').iterdir()), ['a.bvh', 'b.bvh'])
        shared = json.loads((self.folder / 'provenance.json').read_text())
        self.assertEqual(shared['archive'], 'archive/soma_uniform.tar.gz')
        self.assertEqual(shared['revision'], bones_seed.REVISION)
        self.assertEqual(bones_seed.verify(self.folder), 2)

    def test_rerun_is_idempotent(self):
        first = self.extract().read_text()
        self.assertEqual(self.extract().read_text(), first)

    def test_existing_different_file_is_not_overwritten(self):
        (self.folder / 'bvh').mkdir()
        (self.folder / 'bvh/a.bvh').write_bytes(BVH_B)
        with self.assertRaises(FileExistsError):
            self.extract()
        self.assertEqual((self.folder / 'bvh/a.bvh').read_bytes(), BVH_B)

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
        (self.folder / 'bvh/b.bvh').write_bytes(BVH_A)
        with self.assertRaises(ValueError):
            bones_seed.verify(self.folder)

    def test_verify_detects_missing_file(self):
        self.extract()
        (self.folder / 'bvh/b.bvh').unlink()
        with self.assertRaises(FileNotFoundError):
            bones_seed.verify(self.folder)

    def test_existing_archive_is_reused(self):
        self.assertEqual(bones_seed.download_archive(self.folder), self.archive)


class MetadataTest(unittest.TestCase):
    def test_duplicate_filenames_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / 'meta.csv'
            csv_path.write_text('move_soma_uniform_path\nx/1/a.bvh\nx/2/a.bvh\n')
            with self.assertRaises(ValueError):
                bones_seed.read_members(csv_path)


if __name__ == '__main__':
    unittest.main()
