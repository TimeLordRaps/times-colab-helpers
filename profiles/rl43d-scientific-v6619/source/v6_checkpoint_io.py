"""Bounded checkpoint I/O for native models larger than legacy archive limits.

Each payload is a seekable logical stream split into independently hashed files.
The outer CampaignStore verifies each <=7GiB upload before the owner advances its
resume pointer. Rolling slots bound local/current-restore storage; historical Hub
commits preserve prior content identities.
"""
from __future__ import annotations
import bisect
import hashlib
import io
import json
from pathlib import Path

PART_BYTES = 2 * 1024**3
UPLOAD_BYTES = 7 * 1024**3


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(4 * 1024**2), b''): value.update(chunk)
    return value.hexdigest()


class SegmentedWriter(io.RawIOBase):
    """A nonseekable binary sink supported by torch.save's zip writer."""
    def __init__(self, directory, *, part_bytes=PART_BYTES):
        super().__init__()
        if type(part_bytes) is not int or part_bytes < 1: raise ValueError('Positive part_bytes required.')
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        self.part_bytes, self.position = part_bytes, 0
        self.parts, self.handle, self.part_hash, self.part_size = [], None, None, 0
        self.finished = False

    def writable(self): return True
    def seekable(self): return False
    def tell(self): return self.position

    def _finish_part(self):
        if self.handle is None: return
        self.handle.flush()
        self.handle.close()
        self.parts.append({'file': f'part_{len(self.parts):05d}.bin', 'size': self.part_size,
                           'sha256': self.part_hash.hexdigest()})
        self.handle = self.part_hash = None
        self.part_size = 0

    def write(self, value):
        if self.finished or self.closed: raise ValueError('Payload writer is closed.')
        value = memoryview(value).cast('B')
        consumed = 0
        while consumed < len(value):
            if self.handle is None:
                self.handle = (self.directory / f'part_{len(self.parts):05d}.bin').open('xb')
                self.part_hash = hashlib.sha256()
            count = min(self.part_bytes - self.part_size, len(value) - consumed)
            piece = value[consumed:consumed + count]
            written = self.handle.write(piece)
            if written != count: raise IOError('Incomplete payload segment write.')
            self.part_hash.update(piece)
            self.part_size += count
            self.position += count
            consumed += count
            if self.part_size == self.part_bytes: self._finish_part()
        return consumed

    def flush(self):
        if self.handle is not None: self.handle.flush()

    def finish(self):
        if self.finished: return self.manifest
        self._finish_part()
        if not self.parts: raise RuntimeError('Empty optimizer/RNG payload.')
        self.manifest = {'schema': 'rl43d-segmented-checkpoint-stream.v1', 'size': self.position,
                         'part_bytes': self.part_bytes, 'parts': self.parts}
        (self.directory / 'index.json').write_text(json.dumps(self.manifest, indent=2), encoding='utf-8')
        self.finished = True
        return self.manifest

    def close(self):
        # Never publish an index after an incomplete serialization. finish() is
        # explicit and called only after torch.save returns successfully.
        if self.handle is not None:
            self.handle.close()
            self.handle = None
        super().close()


class SegmentedReader(io.RawIOBase):
    """Read/seek without materializing a second many-gigabyte .pt file."""
    def __init__(self, directory):
        super().__init__()
        self.directory = Path(directory).resolve()
        self.manifest = json.loads((self.directory / 'index.json').read_text())
        if self.manifest.get('schema') != 'rl43d-segmented-checkpoint-stream.v1':
            raise RuntimeError('Unknown segmented payload schema.')
        self.parts, self.offsets = [], [0]
        for index, item in enumerate(self.manifest.get('parts', [])):
            if item.get('file') != f'part_{index:05d}.bin' or type(item.get('size')) is not int or item['size'] <= 0:
                raise RuntimeError('Invalid optimizer segment index.')
            path = self.directory / item['file']
            if path.is_symlink() or not path.is_file() or path.stat().st_size != item['size'] or digest(path) != item.get('sha256'):
                raise RuntimeError('Missing or changed optimizer payload segment.')
            self.parts.append(path)
            self.offsets.append(self.offsets[-1] + item['size'])
        if not self.parts or self.offsets[-1] != self.manifest.get('size'):
            raise RuntimeError('Segment sizes differ from the complete payload size.')
        self.position, self.size = 0, self.offsets[-1]
        self.handle, self.handle_index = None, None

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_SET: target = offset
        elif whence == io.SEEK_CUR: target = self.position + offset
        elif whence == io.SEEK_END: target = self.size + offset
        else: raise ValueError('Invalid whence.')
        if not isinstance(target, int) or target < 0: raise ValueError('Invalid negative seek.')
        self.position = target
        return target

    def read(self, size=-1):
        if self.closed: raise ValueError('Payload reader is closed.')
        if size is None or size < 0: size = max(0, self.size - self.position)
        remaining = min(size, max(0, self.size - self.position))
        pieces = []
        while remaining:
            index = bisect.bisect_right(self.offsets, self.position) - 1
            if self.handle_index != index:
                if self.handle is not None: self.handle.close()
                self.handle, self.handle_index = self.parts[index].open('rb'), index
            within = self.position - self.offsets[index]
            self.handle.seek(within)
            count = min(remaining, self.offsets[index + 1] - self.position)
            part = self.handle.read(count)
            if len(part) != count: raise IOError('Optimizer segment changed during read.')
            pieces.append(part)
            self.position += count
            remaining -= count
        return b''.join(pieces)

    def readinto(self, target):
        result = self.read(len(target))
        target[:len(result)] = result
        return len(result)

    def close(self):
        if self.handle is not None: self.handle.close()
        super().close()


def bounded_batches(paths, *, maximum_bytes=UPLOAD_BYTES):
    """Every input file appears exactly once; no archive exceeds the bound."""
    if type(maximum_bytes) is not int or maximum_bytes <= 0: raise ValueError('Positive upload bound required.')
    batches, current, size = [], [], 0
    for path in paths:
        path = Path(path)
        if path.is_symlink() or not path.is_file(): raise RuntimeError('Only regular checkpoint files may be batched.')
        count = path.stat().st_size
        if count > maximum_bytes: raise RuntimeError('Individual checkpoint file exceeds the verified archive bound: ' + path.name)
        if current and size + count > maximum_bytes:
            batches.append(current)
            current, size = [], 0
        current.append(path)
        size += count
    if current: batches.append(current)
    return batches
