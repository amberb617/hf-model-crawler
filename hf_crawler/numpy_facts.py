"""Static facts about one NumPy array file (.npy). Decisions only: no network.

An array whose dtype holds Python objects stores them as a pickle right after
the header, and `numpy.load(allow_pickle=True)` unpickles it. This module finds
that pickle and hands it to the pickle reader. Nothing is unpickled or run.

`numpy.load` chooses by content, not by extension: a file without the NumPy
magic is loaded as a bare pickle. `analyze_npy_bytes` follows the same rule.
"""

import ast
from dataclasses import dataclass, field

from .pickle_facts import PickleFacts, analyze_pickle_bytes

NPY_MAGIC = b"\x93NUMPY"
MAX_HEADER_BYTES = 64 * 1024
_PREAMBLE = len(NPY_MAGIC) + 2


@dataclass
class NpyFacts:
    holds_pickle: bool = False
    malformed: bool = False
    pickle: PickleFacts = field(default_factory=PickleFacts)


def analyze_npy_bytes(data, complete):
    """Facts for an array file whose first bytes are `data`.

    `complete` says whether `data` is the whole file.
    """
    if not data.startswith(NPY_MAGIC):
        return _bare_pickle(data, complete)
    header = _read_header(data)
    if header is None:
        return NpyFacts(malformed=True)
    description, body_start = header
    if not _has_object_field(description.get("descr")):
        return NpyFacts()
    found = analyze_pickle_bytes(data[body_start:], complete)
    return NpyFacts(holds_pickle=True, pickle=found)


def _bare_pickle(data, complete):
    found = analyze_pickle_bytes(data, complete)
    starts_like_pickle = len(data) >= 2 and data[0] == 0x80 and 2 <= data[1] <= 5
    if found.imports or starts_like_pickle:
        return NpyFacts(holds_pickle=True, pickle=found)
    return NpyFacts(malformed=True)  # neither an array file nor a pickle


def _read_header(data):
    """Return (header dict, offset of the array body), or None when malformed."""
    if len(data) < _PREAMBLE + 2:
        return None
    major = data[len(NPY_MAGIC)]
    length_bytes = 2 if major == 1 else 4
    if major not in (1, 2, 3) or len(data) < _PREAMBLE + length_bytes:
        return None
    length = int.from_bytes(data[_PREAMBLE:_PREAMBLE + length_bytes], "little")
    start = _PREAMBLE + length_bytes
    if length > MAX_HEADER_BYTES or start + length > len(data):
        return None
    try:
        description = ast.literal_eval(data[start:start + length].decode("latin-1").strip())
    except (ValueError, SyntaxError, RecursionError, MemoryError):
        return None
    if not isinstance(description, dict) or "descr" not in description:
        return None
    return description, start + length


def _has_object_field(descr):
    """True when the dtype, or any field of a structured dtype, is a Python object."""
    if isinstance(descr, str):
        return descr.lstrip("|<>=")[:1] == "O"
    if isinstance(descr, (list, tuple)):
        return any(_has_object_field(part) for part in descr)
    return False
