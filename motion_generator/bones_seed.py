"""Download, extract and verify the pinned BONES-SEED SOMA Uniform BVH dataset.

Every BVH is checked against the pinned archive and recorded in an index, so later
stages can prove which source file a motion came from.
"""
import csv
import hashlib
import json
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

from motion_generator import REPO_ROOT

DATASET = 'bones-studio/seed'
REVISION = '2f59b2077b9da34dd4e43618e705c7cb962c9a66'
ARCHIVE_NAME = 'soma_uniform.tar.gz'
ARCHIVE_SHA256 = '0c1fd91628d2644d0d7c0b735ae64faa5fa79834280bc1ce7860a871e55f912c'
ARCHIVE_SIZE = 45_188_088_297
LICENSE_NAME = 'LICENSE.md'
LICENSE_SHA256 = 'eb9b70b084e0a5dcda8465a4be2ba2f5b81e3c3800305c727777a3176defbc5f'
METADATA_NAME = 'metadata/seed_metadata_v004.csv'
INDEX_NAME = 'dataset_index.jsonl'
DEFAULT_FOLDER = REPO_ROOT / 'motions/source/bones_seed'

MAX_BVH_BYTES = 100_000_000
CHUNK_BYTES = 16 * 1024 * 1024


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(CHUNK_BYTES), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read_members(metadata_csv):
    """Return {archive member path: metadata row} from the official metadata CSV."""
    with Path(metadata_csv).open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    members = {row['move_soma_uniform_path']: row for row in rows}
    filenames = {PurePosixPath(name).name for name in members}
    if len(members) != len(rows) or len(filenames) != len(rows):
        raise ValueError('Duplicate source paths or filenames in metadata.')
    return members


def download_small_files(folder):
    """Download and pin-check the license and metadata CSV."""
    from huggingface_hub import hf_hub_download

    def fetch(name):
        return Path(hf_hub_download(DATASET, name, repo_type='dataset', revision=REVISION, local_dir=folder))

    license_path = fetch(LICENSE_NAME)
    if sha256_file(license_path) != LICENSE_SHA256:
        raise ValueError('License SHA-256 does not match the pinned revision.')
    return license_path, fetch(METADATA_NAME)


def download_archive(folder):
    """Download the archive with parallel HTTP range requests.

    Data is appended to `<archive>.partial` strictly in order, so an interrupted run
    resumes from the end of the partial file. The archive is published only after
    its SHA-256 matches the pinned value.
    """
    import httpx2
    from huggingface_hub import get_hf_file_metadata, hf_hub_url

    archive = Path(folder) / ARCHIVE_NAME
    if archive.exists():
        return archive
    url = hf_hub_url(DATASET, ARCHIVE_NAME, repo_type='dataset', revision=REVISION)
    remote = get_hf_file_metadata(url, token=True, timeout=30)
    if remote.etag != ARCHIVE_SHA256 or remote.size != ARCHIVE_SIZE:
        raise ValueError('Remote archive does not match the pinned revision.')
    partial = archive.with_name(ARCHIVE_NAME + '.partial')
    offset = partial.stat().st_size if partial.exists() else 0
    if offset > ARCHIVE_SIZE:
        raise ValueError('Partial archive is larger than the official file.')
    print(f'Downloading archive from byte {offset}/{ARCHIVE_SIZE}.', flush=True)
    location = remote.location

    def fetch(bounds):
        nonlocal location
        start, end = bounds
        for attempt in range(3):
            try:
                with httpx2.Client(timeout=60, follow_redirects=True) as client:
                    response = client.get(location, headers={'Range': f'bytes={start}-{end}',
                                                              'Accept-Encoding': 'identity'})
                if response.status_code == 403:  # Signed URL expired; refresh it.
                    location = get_hf_file_metadata(url, token=True, timeout=30).location
                expected_range = f'bytes {start}-{end}/{ARCHIVE_SIZE}'
                if (response.status_code != 206 or response.headers.get('content-range') != expected_range
                        or len(response.content) != end - start + 1):
                    raise ValueError('Invalid range response.')
                return response.content
            except Exception:
                if attempt == 2:
                    raise RuntimeError(f'Range download failed at byte {start}; rerun to resume.') from None
                time.sleep(2 ** attempt)

    with partial.open('ab') as stream, ThreadPoolExecutor(max_workers=8) as pool:
        while offset < ARCHIVE_SIZE:
            # At most 32 chunks (512 MiB) in flight; pool.map keeps them in order.
            stop = min(offset + 32 * CHUNK_BYTES, ARCHIVE_SIZE)
            ranges = [(start, min(start + CHUNK_BYTES, ARCHIVE_SIZE) - 1)
                      for start in range(offset, stop, CHUNK_BYTES)]
            for data in pool.map(fetch, ranges):
                stream.write(data)
                offset += len(data)
            stream.flush()
            print(f'Downloaded {offset}/{ARCHIVE_SIZE} bytes.', flush=True)
    print('Verifying archive SHA-256.', flush=True)
    if sha256_file(partial) != ARCHIVE_SHA256:
        raise ValueError('Downloaded archive SHA-256 mismatch.')
    partial.replace(archive)
    return archive


def provenance(member, digest, license_path, root, archive_sha256):
    return {
        'dataset': DATASET, 'revision': REVISION, 'archive': ARCHIVE_NAME,
        'archive_member': member, 'archive_sha256': archive_sha256, 'sha256': digest,
        'license': 'BONES-SEED Dataset License Agreement',
        'license_file': str(Path(license_path).relative_to(root)),
        'license_sha256': LICENSE_SHA256,
    }


def write_atomic(path, data):
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_bytes(data)
    temporary.replace(path)


def extract(archive, folder, members, license_path, *, root=REPO_ROOT, archive_sha256=ARCHIVE_SHA256):
    """Extract every expected BVH into `folder` and write the index.

    Existing BVHs are hash-checked and never overwritten. Each BVH gets a
    `.source.json` provenance sidecar. The index is published only after all
    expected members were seen.
    """
    folder = Path(folder)
    index = folder / INDEX_NAME
    pending = index.with_name(INDEX_NAME + '.tmp')
    seen = set()
    with tarfile.open(archive, 'r|gz') as stream, pending.open('w') as records:
        for member in stream:
            name = member.name.removeprefix('./')
            if member.isdir() or not name.endswith('.bvh'):
                continue
            if name not in members or name in seen or not member.isfile() or member.size > MAX_BVH_BYTES:
                raise ValueError(f'Unexpected archive member: {name}')
            data = stream.extractfile(member).read()
            if len(data) != member.size or not data.lstrip().startswith(b'HIERARCHY'):
                raise ValueError(f'Invalid BVH: {name}')
            digest = hashlib.sha256(data).hexdigest()
            path = folder / PurePosixPath(name).name
            if path.exists():
                if sha256_file(path) != digest:
                    raise FileExistsError(f'Existing file differs from the archive: {path}')
            else:
                write_atomic(path, data)
            sidecar = path.with_suffix('.source.json')
            if sidecar.exists():
                old = json.loads(sidecar.read_text())
                if old.get('sha256') != digest or old.get('revision') != REVISION:
                    raise ValueError(f'Conflicting provenance record: {sidecar}')
            else:
                record = provenance(name, digest, license_path, root, archive_sha256)
                write_atomic(sidecar, (json.dumps(record, indent=2) + '\n').encode())
            records.write(json.dumps({'source': str(path.relative_to(root)), 'sha256': digest,
                                      'archive_member': name}) + '\n')
            seen.add(name)
            if len(seen) % 1000 == 0:
                print(f'Extracted and verified {len(seen)}/{len(members)}', flush=True)
    missing = set(members) - seen
    if missing:
        pending.unlink()
        raise ValueError(f'Archive is missing {len(missing)} expected motions.')
    pending.replace(index)
    return index


def verify(folder, *, root=REPO_ROOT):
    """Offline check: every indexed BVH exists and matches its recorded SHA-256.

    Returns the number of verified files; raises on the first problem.
    """
    index = Path(folder) / INDEX_NAME
    if not index.exists():
        raise FileNotFoundError(f'No dataset index: {index}')
    count = 0
    with index.open() as stream:
        for line in stream:
            record = json.loads(line)
            path = Path(root) / record['source']
            if not path.is_file():
                raise FileNotFoundError(f'Missing BVH: {path}')
            if sha256_file(path) != record['sha256']:
                raise ValueError(f'SHA-256 mismatch: {path}')
            count += 1
            if count % 10000 == 0:
                print(f'Verified {count}', flush=True)
    return count


def download(folder=DEFAULT_FOLDER):
    """Full pipeline: small files, archive, extraction. Safe to re-run."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    license_path, metadata_csv = download_small_files(folder)
    members = read_members(metadata_csv)
    print(f'Metadata lists {len(members)} motions.', flush=True)
    archive_existed = (folder / ARCHIVE_NAME).exists()
    archive = download_archive(folder)
    if archive_existed:
        print('Verifying existing archive SHA-256.', flush=True)
        if sha256_file(archive) != ARCHIVE_SHA256:
            raise ValueError('Existing archive SHA-256 mismatch.')
    index = extract(archive, folder, members, license_path)
    print(f'COMPLETE: {len(members)} verified BVHs indexed in {index}', flush=True)
    return index
