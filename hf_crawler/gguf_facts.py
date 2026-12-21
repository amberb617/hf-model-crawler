"""Static facts about the header of one GGUF file. Decisions only: no network.

A GGUF file carries no code. The risk is a header built to crash or corrupt
the program that loads it: counts and lengths larger than the file, a zero
where the loader divides, a tensor shape that overflows. This module counts
those. It reads the header only and never looks at tensor data.
"""

import struct
from dataclasses import dataclass

GGUF_MAGIC = b"GGUF"
KNOWN_VERSIONS = (1, 2, 3)
# llama.cpp allows 4; image and video models saved by other tools use 5.
MAX_DIMENSIONS = 8
STRING, ARRAY = 8, 9
_SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
# A loader divides by these, so zero is never a valid value.
_NEVER_ZERO_SUFFIXES = (".block_count", ".context_length", ".embedding_length")
_NEVER_ZERO_KEYS = ("general.alignment",)
# Projector files for vision and audio set the block count of an unused encoder to zero.
_MAY_BE_ZERO_PREFIXES = ("clip.",)


@dataclass
class GgufFacts:
    is_gguf: bool = False
    anomalies: int = 0
    fully_parsed: bool = False


class _OutOfData(Exception):
    """The buffer ended before the header did. Not a fault of the file."""


class _Malformed(Exception):
    """The header states something the file cannot hold."""


class _Reader:
    def __init__(self, data, file_size, wide, byte_order="<"):
        self.data, self.file_size, self.pos = data, file_size, 0
        self.size_format = "Q" if wide else "I"
        self.byte_order = byte_order

    def take(self, count):
        if count > self.file_size - self.pos:
            raise _Malformed
        if self.pos + count > len(self.data):
            raise _OutOfData
        chunk = self.data[self.pos:self.pos + count]
        self.pos += count
        return chunk

    def number(self, code):
        return struct.unpack(self.byte_order + code, self.take(struct.calcsize(code)))[0]

    def size(self):
        return self.number(self.size_format)

    def string(self):
        return self.take(self.size())

    def value(self, kind):
        if kind in _SCALARS:
            return self.number(_SCALARS[kind])
        if kind == STRING:
            return self.string()
        if kind == ARRAY:
            item_kind, count = self.number("I"), self.size()
            if item_kind == ARRAY or count > self.file_size:
                raise _Malformed
            for _ in range(count):
                self.value(item_kind)
            return None
        raise _Malformed


def analyze_gguf_bytes(data, file_size):
    """Facts for a GGUF file of `file_size` bytes whose first bytes are `data`."""
    if not data.startswith(GGUF_MAGIC) or len(data) < 8:
        return GgufFacts()
    facts = GgufFacts(is_gguf=True)
    byte_order, version = _byte_order_and_version(data[4:8])
    if version not in KNOWN_VERSIONS:
        facts.anomalies += 1
        return facts
    reader = _Reader(data, file_size, wide=version >= 2, byte_order=byte_order)
    reader.pos = 8
    try:
        tensor_count, pair_count = reader.size(), reader.size()
        if max(tensor_count, pair_count) > file_size:
            raise _Malformed
        for _ in range(pair_count):
            key = reader.string().decode("utf-8", "replace")
            value = reader.value(reader.number("I"))
            facts.anomalies += int(_must_not_be_zero(key) and value == 0)
        for _ in range(tensor_count):
            facts.anomalies += int(_tensor_is_impossible(reader, file_size))
        facts.fully_parsed = True
    except _Malformed:
        facts.anomalies += 1
    except (_OutOfData, struct.error):
        pass
    return facts


def _byte_order_and_version(field):
    """GGUF files built for big-endian machines (IBM s390x) store every number reversed."""
    little = struct.unpack("<I", field)[0]
    big = struct.unpack(">I", field)[0]
    if little not in KNOWN_VERSIONS and big in KNOWN_VERSIONS:
        return ">", big
    return "<", little


def _must_not_be_zero(key):
    if key.startswith(_MAY_BE_ZERO_PREFIXES):
        return False
    return key in _NEVER_ZERO_KEYS or key.endswith(_NEVER_ZERO_SUFFIXES)


def _tensor_is_impossible(reader, file_size):
    reader.string()
    dimensions = reader.number("I")
    if dimensions > MAX_DIMENSIONS:
        raise _Malformed
    elements = 1
    for _ in range(dimensions):
        elements *= reader.size()
    reader.number("I")
    reader.number("Q")
    # No GGUF type stores a weight in less than one bit. The data offset is not
    # checked: an upload that stopped early has offsets past its end and is common.
    # A one-dimensional tensor of length zero is an empty marker that real exporters
    # write. A zero inside a larger shape is what the divide-by-zero files use.
    empty_shape = elements == 0 and dimensions >= 2
    return empty_shape or elements > file_size * 8
