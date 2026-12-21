"""A read-only, seekable view of one remote file, read with byte-range requests.

It lets `zipfile` read the index of a multi-gigabyte archive without a download.
"""

import io

from .http_client import Failure

BLOCK = 256 * 1024


class RemoteReadError(OSError):
    def __init__(self, code):
        super().__init__(code)
        self.code = code


class RemoteFile(io.RawIOBase):
    def __init__(self, client, repo_id, revision, path, size, max_fetch_bytes):
        super().__init__()
        self._client = client
        self._where = (repo_id, revision, path)
        self._size = size
        self._budget = max_fetch_bytes
        self._blocks = {}
        self._pos = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self._pos

    def seek(self, offset, whence=io.SEEK_SET):
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self._pos, io.SEEK_END: self._size}[whence]
        self._pos = max(0, base + offset)
        return self._pos

    def read(self, n=-1):
        end = self._size if n is None or n < 0 else min(self._size, self._pos + n)
        chunks = []
        while self._pos < end:
            index = self._pos // BLOCK
            block = self._block(index)
            inside = self._pos - index * BLOCK
            take = block[inside:inside + (end - self._pos)]
            if not take:
                break
            chunks.append(take)
            self._pos += len(take)
        return b"".join(chunks)

    def readinto(self, buffer):
        data = self.read(len(buffer))
        buffer[:len(data)] = data
        return len(data)

    def _block(self, index):
        if index not in self._blocks:
            start = index * BLOCK
            end = min(self._size, start + BLOCK) - 1
            if self._budget < end - start + 1:
                raise RemoteReadError("fetch_budget")
            data = self._client.get_file_range(*self._where, start, end)
            if isinstance(data, Failure):
                raise RemoteReadError(data.code)
            self._budget -= len(data)
            self._blocks[index] = data
        return self._blocks[index]
