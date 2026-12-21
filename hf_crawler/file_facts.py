"""Facts about the files of one repo: formats, magic bytes, pickle, NumPy, GGUF, Keras and TensorFlow content.

The format rules at the top are decisions (no I/O). `inspect_files` is the
service that reads the remote bytes those rules need.
"""

import json
import os
import zipfile
import zlib
from dataclasses import dataclass, field

from .gguf_facts import analyze_gguf_bytes
from .http_client import Failure
from .numpy_facts import NPY_MAGIC, analyze_npy_bytes
from .pickle_facts import PickleFacts, analyze_pickle_bytes
from .remote_file import RemoteFile, RemoteReadError
from .schema import FORMATS
from .tf_graph_facts import analyze_tf_graph_bytes

EXTENSION_FORMAT = {
    ".safetensors": "safetensors", ".gguf": "gguf", ".onnx": "onnx",
    ".bin": "pickle", ".pt": "pickle", ".pth": "pickle", ".pkl": "pickle",
    ".pickle": "pickle", ".ckpt": "pickle", ".joblib": "pickle", ".dill": "pickle",
    ".h5": "keras", ".hdf5": "keras", ".keras": "keras",
    ".npy": "numpy", ".npz": "numpy",
    ".pb": "tfgraph",
    ".zip": "archive", ".7z": "archive", ".tar": "archive", ".gz": "archive",
    ".tgz": "archive", ".rar": "archive",
    ".py": "script", ".sh": "script", ".bat": "script", ".ps1": "script",
}
SHELL_EXTENSIONS = {".sh", ".bat", ".ps1"}
# Extensions that are always a bare pickle, so a headerless (protocol 0) stream is expected.
BARE_PICKLE_EXTENSIONS = {".pkl", ".pickle", ".joblib", ".dill"}
EXPECTED_CONTAINERS = {
    "pickle": {"zip", "pickle"},
    "safetensors": {"safetensors"},
    "gguf": {"gguf"},
    "keras": {"hdf5", "zip"},
}
MAGIC_BYTES = 16
# A Keras HDF5 file keeps its layer list as JSON text; this key marks it.
_KERAS_CONFIG_MARKER = b'"class_name"'
UNKNOWN_PROBE_BYTES = 64 * 1024
# A SavedModel keeps its Keras layer list, as JSON text, in this file beside the graph.
KERAS_METADATA_NAME = "keras_metadata.pb"
# Holds a hash of the SavedModel and no graph.
TF_FINGERPRINT_NAME = "fingerprint.pb"
_LAMBDA_MARKERS = ('"class_name": "Lambda"', '"class_name":"Lambda"')


@dataclass(frozen=True)
class RepoFile:
    path: str
    size: int

    @property
    def extension(self):
        return os.path.splitext(self.path)[1].lower()

    @property
    def format(self):
        return EXTENSION_FORMAT.get(self.extension)


@dataclass(frozen=True)
class Limits:
    max_files_inspected: int = 25
    max_pickle_bytes: int = 8 * 1024 * 1024
    max_fetch_bytes_per_file: int = 24 * 1024 * 1024
    max_zip_members: int = 20
    max_gguf_files: int = 3
    max_gguf_bytes: int = 2 * 1024 * 1024
    max_keras_h5_bytes: int = 8 * 1024 * 1024
    max_tf_graph_files: int = 12
    max_tf_graph_bytes: int = 8 * 1024 * 1024


@dataclass
class FileFacts:
    magic_checked: int = 0
    magic_mismatches: int = 0
    pickle_files_read: int = 0
    pickle_bytes_not_read: int = 0
    pickle: PickleFacts = field(default_factory=PickleFacts)
    keras_files_read: int = 0
    keras_lambda_found: bool = False
    numpy_files_read: int = 0
    numpy_pickle_count: int = 0
    numpy_malformed_count: int = 0
    gguf_files_read: int = 0
    gguf_anomalies: int = 0
    tf_graph_files_read: int = 0
    tf_graph_file_ops: int = 0
    tf_graph_network_ops: int = 0
    errors: list = field(default_factory=list)


def detect_container(head):
    """Name the container from a file's first bytes, or 'unknown'."""
    if head[:4] == b"PK\x03\x04":
        return "zip"
    if head[:6] == b"7z\xbc\xaf\x27\x1c":
        return "7z"
    if head[:4] == b"GGUF":
        return "gguf"
    if head[:6] == NPY_MAGIC:
        return "npy"
    if head[:8] == b"\x89HDF\r\n\x1a\n":
        return "hdf5"
    if head[:4] == b"Rar!":
        return "rar"
    if head[:2] == b"\x1f\x8b":
        return "gzip"
    if len(head) >= 2 and head[0] == 0x80 and 2 <= head[1] <= 5:
        return "pickle"
    if len(head) >= 9 and head[8:9] == b"{" and int.from_bytes(head[:8], "little") < 100 * 1024 * 1024:
        return "safetensors"
    return "unknown"


def is_magic_mismatch(file_format, container):
    """True when the content is a known container that the extension does not allow."""
    expected = EXPECTED_CONTAINERS.get(file_format)
    return expected is not None and container != "unknown" and container not in expected


def summarize_formats(files):
    counts = dict.fromkeys(FORMATS, 0)
    sizes = dict.fromkeys(FORMATS, 0)
    for file in files:
        if file.format in counts:
            counts[file.format] += 1
            sizes[file.format] += file.size
    return counts, sizes


def pickle_without_safetensors_twin(files):
    """True when a folder holds pickle weights and no safetensors file beside them."""
    safe_folders = {os.path.dirname(f.path) for f in files if f.format == "safetensors"}
    return any(f.format == "pickle" and os.path.dirname(f.path) not in safe_folders for f in files)


def files_to_inspect(files, limit):
    """Model files whose bytes we check, riskiest formats first."""
    order = {"pickle": 0, "numpy": 1, "keras": 2, "tfgraph": 3, "archive": 4, "safetensors": 5, "gguf": 6}
    wanted = [f for f in files if f.format in order and f.size > 0 and not is_tf_fingerprint(f)]
    return sorted(wanted, key=lambda f: (order[f.format], f.path))[:limit]


def inspect_files(client, repo_id, revision, files, limits):
    facts = FileFacts()
    chosen = files_to_inspect(files, limits.max_files_inspected)
    chosen_paths = {f.path for f in chosen}
    for file in files:
        if file.format == "pickle" and file.path not in chosen_paths:
            facts.pickle_bytes_not_read += file.size
    for file in chosen:
        _inspect_one(client, repo_id, revision, file, limits, facts)
    return facts


def _inspect_one(client, repo_id, revision, file, limits, facts):
    if file.format == "tfgraph":
        return _read_tf_graph(client, repo_id, revision, file, limits, facts)
    head = client.get_file_range(repo_id, revision, file.path, 0, min(file.size, MAGIC_BYTES) - 1)
    if isinstance(head, Failure):
        facts.errors.append(f"magic:{head.code}")
        if file.format == "pickle":
            facts.pickle_bytes_not_read += file.size
        return
    container = detect_container(head)
    facts.magic_checked += 1
    if is_magic_mismatch(file.format, container):
        facts.magic_mismatches += 1
    if file.format == "pickle":
        read = _read_pickle_file(client, repo_id, revision, file, container, limits, facts)
        if read:
            facts.pickle_files_read += 1
        else:
            facts.pickle_bytes_not_read += file.size
    elif file.format == "numpy":
        _read_numpy_file(client, repo_id, revision, file, container, limits, facts)
    elif file.format == "keras" and container == "zip":
        _read_keras_archive(client, repo_id, revision, file, limits, facts)
    elif file.format == "keras" and container == "hdf5":
        _read_keras_hdf5(client, repo_id, revision, file, limits, facts)
    elif file.format == "gguf" and container == "gguf" and facts.gguf_files_read < limits.max_gguf_files:
        _read_gguf_header(client, repo_id, revision, file, limits, facts)


def _read_pickle_file(client, repo_id, revision, file, container, limits, facts):
    if container == "zip":
        return _read_zipped_pickles(client, repo_id, revision, file, limits, facts)
    if container not in ("pickle", "unknown"):
        return False
    wanted = min(file.size, limits.max_pickle_bytes if container == "pickle" else UNKNOWN_PROBE_BYTES)
    data = client.get_file_range(repo_id, revision, file.path, 0, wanted - 1)
    if isinstance(data, Failure):
        facts.errors.append(f"pickle:{data.code}")
        return False
    found = analyze_pickle_bytes(data, complete=len(data) >= file.size)
    if container == "pickle" or found.imports or file.extension in BARE_PICKLE_EXTENSIONS:
        facts.pickle.merge(found)
    # Otherwise the bytes are no known container and hold no pickle imports: other
    # binary data behind a shared extension (OpenVINO or Core ML ".bin"). Checked, nothing to add.
    return True


def _read_zipped_pickles(client, repo_id, revision, file, limits, facts):
    try:
        with _open_zip(client, repo_id, revision, file, limits) as archive:
            members = [m for m in archive.infolist() if m.filename.endswith((".pkl", ".pickle"))]
            for member in members[:limits.max_zip_members]:
                with archive.open(member) as stream:
                    data = stream.read(limits.max_pickle_bytes)
                facts.pickle.merge(analyze_pickle_bytes(data, complete=len(data) >= member.file_size))
        return True
    except (RemoteReadError, zipfile.BadZipFile, NotImplementedError, RuntimeError, EOFError) as error:
        facts.errors.append(f"zip:{getattr(error, 'code', type(error).__name__)}")
        return False


def _read_keras_archive(client, repo_id, revision, file, limits, facts):
    try:
        with _open_zip(client, repo_id, revision, file, limits) as archive:
            if "config.json" in archive.namelist():
                with archive.open("config.json") as stream:
                    config = stream.read(limits.max_pickle_bytes).decode("utf-8", "replace")
                facts.keras_lambda_found = facts.keras_lambda_found or has_keras_lambda(config)
        facts.keras_files_read += 1
    except (RemoteReadError, zipfile.BadZipFile, NotImplementedError, RuntimeError, EOFError) as error:
        facts.errors.append(f"keras:{getattr(error, 'code', type(error).__name__)}")


def _read_keras_hdf5(client, repo_id, revision, file, limits, facts):
    """Look for a Lambda layer in the layer list of a Keras HDF5 file.

    HDF5 is not parsed: the layer list is plain JSON text inside the file. The
    file counts as read when all of it was fetched or the layer list was seen.
    """
    wanted = min(file.size, limits.max_keras_h5_bytes)
    data = client.get_file_range(repo_id, revision, file.path, 0, wanted - 1)
    if isinstance(data, Failure):
        facts.errors.append(f"keras:{data.code}")
        return
    if has_keras_lambda(data.decode("latin-1")):
        facts.keras_lambda_found = True
    if len(data) >= file.size or _KERAS_CONFIG_MARKER in data:
        facts.keras_files_read += 1


def _read_numpy_file(client, repo_id, revision, file, container, limits, facts):
    """`numpy.load` picks the loader from the content, so this does too."""
    if container == "zip":
        found = _read_zipped_arrays(client, repo_id, revision, file, limits, facts)
    else:
        wanted = min(file.size, limits.max_pickle_bytes)
        data = client.get_file_range(repo_id, revision, file.path, 0, wanted - 1)
        if isinstance(data, Failure):
            facts.errors.append(f"numpy:{data.code}")
            return
        found = [analyze_npy_bytes(data, complete=len(data) >= file.size)]
    if found is None:
        return
    facts.numpy_files_read += 1
    for array in found:
        facts.numpy_pickle_count += int(array.holds_pickle)
        facts.numpy_malformed_count += int(array.malformed)
        facts.pickle.merge(array.pickle)


def _read_zipped_arrays(client, repo_id, revision, file, limits, facts):
    try:
        found = []
        with _open_zip(client, repo_id, revision, file, limits) as archive:
            for member in archive.infolist()[:limits.max_zip_members]:
                with archive.open(member) as stream:
                    data = stream.read(limits.max_pickle_bytes)
                found.append(analyze_npy_bytes(data, complete=len(data) >= member.file_size))
        return found
    except (RemoteReadError, zipfile.BadZipFile, NotImplementedError, RuntimeError, EOFError,
            zlib.error) as error:
        facts.errors.append(f"numpy:{getattr(error, 'code', type(error).__name__)}")
        if isinstance(error, RemoteReadError):
            return None  # the network failed, so the file was not read
        facts.numpy_malformed_count += 1  # the bytes arrived and are not a usable archive
        return []


def _read_gguf_header(client, repo_id, revision, file, limits, facts):
    wanted = min(file.size, limits.max_gguf_bytes)
    data = client.get_file_range(repo_id, revision, file.path, 0, wanted - 1)
    if isinstance(data, Failure):
        facts.errors.append(f"gguf:{data.code}")
        return
    found = analyze_gguf_bytes(data, file.size)
    facts.gguf_files_read += 1
    facts.gguf_anomalies += found.anomalies


def is_tf_fingerprint(file):
    return os.path.basename(file.path) == TF_FINGERPRINT_NAME


def is_tf_graph_file(file):
    """A `.pb` file that can hold a graph: not the fingerprint, not the Keras layer list."""
    name = os.path.basename(file.path)
    return file.format == "tfgraph" and name not in (TF_FINGERPRINT_NAME, KERAS_METADATA_NAME)


def _read_tf_graph(client, repo_id, revision, file, limits, facts):
    """Read a `.pb` file. Graphs with large weights inside are read up to the byte limit only."""
    is_layer_list = os.path.basename(file.path) == KERAS_METADATA_NAME
    if not is_layer_list and facts.tf_graph_files_read >= limits.max_tf_graph_files:
        return
    wanted = min(file.size, limits.max_tf_graph_bytes)
    data = client.get_file_range(repo_id, revision, file.path, 0, wanted - 1)
    if isinstance(data, Failure):
        facts.errors.append(f"tfgraph:{data.code}")
        return
    if is_layer_list:
        facts.keras_lambda_found = facts.keras_lambda_found or has_keras_lambda(data.decode("latin-1"))
        return
    found = analyze_tf_graph_bytes(data)
    facts.tf_graph_files_read += 1
    facts.tf_graph_file_ops += found.file_ops
    facts.tf_graph_network_ops += found.network_ops


def has_keras_lambda(config_text):
    return any(marker in config_text for marker in _LAMBDA_MARKERS)


def _open_zip(client, repo_id, revision, file, limits):
    remote = RemoteFile(client, repo_id, revision, file.path, file.size, limits.max_fetch_bytes_per_file)
    return zipfile.ZipFile(remote)


def parse_json_text(raw):
    try:
        return json.loads(raw.decode("utf-8", "replace"))
    except ValueError:
        return None
