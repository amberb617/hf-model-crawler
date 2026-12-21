"""Static facts about one TensorFlow graph file (`saved_model.pb`, a frozen graph).

Decisions only: no network. A TensorFlow graph carries no Python code, but some
of its operations read files, write files or open network connections when the
model is loaded or run. This module counts those operations. Nothing is loaded
or run.

The protobuf is not parsed. Each graph node stores its operation name as a
string field with tag 0x12 followed by a one-byte length, so the bytes are
searched for that exact pattern. A different field that happens to hold the
same name would also match; for names this specific that is rare.
"""

from dataclasses import dataclass

# Read or list files on the machine that runs the model.
_FILE_READ_OPS = (
    "ReadFile", "MatchingFiles", "MatchingFilesDataset", "ExperimentalMatchingFilesDataset",
    "CSVDataset", "CSVDatasetV2", "ExperimentalCSVDataset",
    "FixedLengthRecordDataset", "FixedLengthRecordDatasetV2",
    "ImmutableConst", "WholeFileReader", "WholeFileReaderV2",
    "SqlDataset", "ExperimentalSqlDataset", "LMDBDataset", "ExperimentalLMDBDataset",
)
# Write files outside the model's own checkpoint. `SaveV2` is left out: every SavedModel has it.
_FILE_WRITE_OPS = (
    "WriteFile", "Save", "SaveSlices", "DistributedSave",
    "DebugIdentity", "DebugIdentityV2", "DebugIdentityV3",
)
_NETWORK_OPS = (
    "RpcCall", "RpcClient", "RpcServer", "RpcServerRegister", "RpcServerStart",
    "DataServiceDataset", "DataServiceDatasetV2", "DataServiceDatasetV3", "DataServiceDatasetV4",
    "RegisterDataset", "RegisterDatasetV2",
)
# `PrintV2` writes to the console in normal use. It writes a file only with this stream prefix.
_PRINT_OP, _PRINT_TO_FILE_MARKER = "PrintV2", b"file://"
_OP_FIELD_TAG = b"\x12"
_GRAPH_MARKERS = (b"\x12\x05Const", b"\x12\x0bPlaceholder", b"\x12\x04NoOp")


@dataclass
class TfGraphFacts:
    is_graph: bool = False
    file_ops: int = 0
    network_ops: int = 0


def analyze_tf_graph_bytes(data):
    """Count the distinct risky operations named in the bytes of a graph file."""
    facts = TfGraphFacts(is_graph=any(marker in data for marker in _GRAPH_MARKERS))
    facts.file_ops = sum(1 for name in _FILE_READ_OPS + _FILE_WRITE_OPS if _names_op(data, name))
    if _names_op(data, _PRINT_OP) and _PRINT_TO_FILE_MARKER in data:
        facts.file_ops += 1
    facts.network_ops = sum(1 for name in _NETWORK_OPS if _names_op(data, name))
    facts.is_graph = facts.is_graph or bool(facts.file_ops or facts.network_ops)
    return facts


def _names_op(data, name):
    encoded = name.encode()
    return _OP_FIELD_TAG + bytes([len(encoded)]) + encoded in data
