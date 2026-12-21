import io
import os
import pickle
import struct
import unittest
import zipfile
from datetime import datetime, timezone

from hf_crawler.gguf_facts import analyze_gguf_bytes
from hf_crawler.numpy_facts import analyze_npy_bytes
from hf_crawler.repo_row import crawl_repo
from hf_crawler.tf_graph_facts import analyze_tf_graph_bytes
from tests.test_crawl_repo import FakeClient, RunsCommand

NOW = datetime(2026, 12, 20, tzinfo=timezone.utc)


def npy(descr, body, version=1):
    header = ("{'descr': %r, 'fortran_order': False, 'shape': (1,), }" % (descr,)).encode()
    length = struct.pack("<H" if version == 1 else "<I", len(header))
    return b"\x93NUMPY" + bytes([version, 0]) + length + header + body


def npz(members):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    return buffer.getvalue()


def gguf_string(text, order="<"):
    return struct.pack(order + "Q", len(text)) + text.encode()


def gguf(pairs=(), tensors=(), version=3, tensor_count=None, pair_count=None, order="<"):
    """`pairs` are (key, uint32 value); `tensors` are (name, dims, offset)."""
    out = b"GGUF" + struct.pack(order + "I", version)
    out += struct.pack(order + "QQ", len(tensors) if tensor_count is None else tensor_count,
                       len(pairs) if pair_count is None else pair_count)
    for key, value in pairs:
        out += gguf_string(key, order) + struct.pack(order + "II", 4, value)
    for name, dims, offset in tensors:
        out += gguf_string(name, order) + struct.pack(order + "I", len(dims))
        out += b"".join(struct.pack(order + "Q", dim) for dim in dims) + struct.pack(order + "IQ", 0, offset)
    return out + b"\x00" * 64


def tf_graph(*ops, extra=b""):
    """Bytes shaped like a GraphDef: one node per operation name."""
    nodes = b"".join(b"\x0a\x04node\x12" + bytes([len(op)]) + op.encode() for op in ("Const",) + ops)
    return nodes + extra


EVIL = pickle.dumps(RunsCommand(), protocol=2)
SYSTEM = f"{os.system.__module__}.system"


class NpyFactsTest(unittest.TestCase):
    def test_plain_numeric_array_holds_no_pickle(self):
        facts = analyze_npy_bytes(npy("<f8", b"\x00" * 8), complete=True)
        self.assertFalse(facts.holds_pickle or facts.malformed)

    def test_object_array_pickle_is_read_not_run(self):
        for version in (1, 2):
            facts = analyze_npy_bytes(npy("|O", EVIL, version), complete=True)
            self.assertTrue(facts.holds_pickle)
            self.assertEqual(facts.pickle.imports, {SYSTEM})

    def test_object_field_in_a_structured_dtype_is_found(self):
        facts = analyze_npy_bytes(npy([("a", "<i4"), ("b", "|O")], EVIL), complete=True)
        self.assertEqual(facts.pickle.imports, {SYSTEM})

    def test_file_without_the_magic_is_a_bare_pickle_as_numpy_treats_it(self):
        facts = analyze_npy_bytes(EVIL, complete=True)
        self.assertTrue(facts.holds_pickle)
        self.assertEqual(facts.pickle.imports, {SYSTEM})

    def test_bad_header_is_malformed(self):
        cut = npy("|O", EVIL)[:14]
        lying_length = b"\x93NUMPY\x01\x00\xff\xff{'descr': '|O'}"
        not_a_dict = b"\x93NUMPY\x01\x00\x02\x00[]"
        for data in (cut, lying_length, not_a_dict, b"hello world, not an array"):
            self.assertTrue(analyze_npy_bytes(data, complete=True).malformed, data)

    def test_truncated_object_pickle_is_a_broken_stream(self):
        facts = analyze_npy_bytes(npy("|O", EVIL[:-3]), complete=True)
        self.assertTrue(facts.holds_pickle)
        self.assertEqual(facts.pickle.broken_streams, 1)


class GgufFactsTest(unittest.TestCase):
    def test_sound_header_has_no_anomaly(self):
        data = gguf([("general.alignment", 32), ("llama.block_count", 12)], [("w", (4, 4), 0)])
        facts = analyze_gguf_bytes(data, len(data))
        self.assertEqual((facts.is_gguf, facts.anomalies, facts.fully_parsed), (True, 0, True))

    def test_zero_where_the_loader_divides_is_an_anomaly(self):
        data = gguf([("general.alignment", 0), ("llama.block_count", 0), ("llama.vocab_size", 0)])
        self.assertEqual(analyze_gguf_bytes(data, len(data)).anomalies, 2)

    def test_counts_and_shapes_the_file_cannot_hold_are_anomalies(self):
        huge_count = gguf(tensor_count=2**60)
        huge_shape = gguf(tensors=[("w", (2**40, 2**40), 0)])
        empty_shape = gguf(tensors=[("w", (0, 4), 0)])
        too_many_dims = gguf(tensors=[("w", (1,) * 9, 0)])
        unknown_version = gguf(version=99)
        for data in (huge_count, huge_shape, empty_shape, too_many_dims, unknown_version):
            self.assertEqual(analyze_gguf_bytes(data, len(data)).anomalies, 1)

    def test_video_model_shapes_and_cut_off_uploads_are_not_anomalies(self):
        five_dims = gguf(tensors=[("patch_embedding.weight", (2, 2, 1, 36, 5), 0)])
        offset_past_end = gguf(tensors=[("w", (2, 2), 2**50)])
        for data in (five_dims, offset_past_end):
            self.assertEqual(analyze_gguf_bytes(data, len(data)).anomalies, 0)

    def test_projector_files_and_empty_marker_tensors_are_not_anomalies(self):
        unused_encoder = gguf([("clip.vision.block_count", 0), ("clip.audio.block_count", 0)])
        empty_marker = gguf(tensors=[("__index_timestep_zero__", (0,), 0)])
        for data in (unused_encoder, empty_marker):
            self.assertEqual(analyze_gguf_bytes(data, len(data)).anomalies, 0)

    def test_big_endian_file_is_read_in_its_own_byte_order(self):
        clean = gguf([("general.alignment", 32)], [("w", (4, 4), 0)], order=">")
        facts = analyze_gguf_bytes(clean, len(clean))
        self.assertEqual((facts.anomalies, facts.fully_parsed), (0, True))
        crafted = gguf([("general.alignment", 0)], [("w", (4, 0), 0)], order=">")
        self.assertEqual(analyze_gguf_bytes(crafted, len(crafted)).anomalies, 2)

    def test_header_longer_than_the_bytes_read_is_not_an_anomaly(self):
        data = gguf([("general.alignment", 32)], [("w", (4, 4), 0)])
        facts = analyze_gguf_bytes(data[:40], file_size=10**9)
        self.assertEqual((facts.anomalies, facts.fully_parsed), (0, False))

    def test_other_content_is_not_gguf(self):
        self.assertFalse(analyze_gguf_bytes(b"PK\x03\x04 not gguf", 16).is_gguf)


class TfGraphFactsTest(unittest.TestCase):
    def test_plain_graph_has_no_risky_operation(self):
        facts = analyze_tf_graph_bytes(tf_graph("MatMul", "SaveV2", "RestoreV2", "PrintV2"))
        self.assertEqual((facts.is_graph, facts.file_ops, facts.network_ops), (True, 0, 0))

    def test_file_and_network_operations_are_counted_once_each(self):
        facts = analyze_tf_graph_bytes(tf_graph("ReadFile", "ReadFile", "WriteFile", "RpcCall"))
        self.assertEqual((facts.file_ops, facts.network_ops), (2, 1))

    def test_print_counts_only_when_it_writes_a_file(self):
        to_file = tf_graph("PrintV2", extra=b"file:///tmp/out")
        self.assertEqual(analyze_tf_graph_bytes(to_file).file_ops, 1)

    def test_a_longer_name_that_contains_a_risky_one_does_not_match(self):
        self.assertEqual(analyze_tf_graph_bytes(tf_graph("ReadFileFoo", "SaveV2")).file_ops, 0)

    def test_other_bytes_are_not_a_graph(self):
        self.assertFalse(analyze_tf_graph_bytes(b"\x00" * 64).is_graph)


class CrawlFormatsTest(unittest.TestCase):
    def crawl(self, files, **kwargs):
        return crawl_repo(FakeClient(files, **kwargs), "someone/model", NOW, {})

    def test_pickle_in_npy_and_npz_reaches_the_pickle_columns(self):
        for files in ({"a.npy": npy("|O", EVIL)}, {"a.npz": npz({"x.npy": npy("|O", EVIL)})},
                      {"a.npz": EVIL}):
            row = self.crawl(files)
            self.assertEqual((row["numpy_file_count"], row["numpy_files_read"], row["numpy_pickle_count"]),
                             (1, 1, 1), files)
            self.assertEqual(row["dangerous_import_count"], 1)
            self.assertEqual(row["pickle_imports"], SYSTEM)
            self.assertEqual(row["pickle_file_count"], 0)

    def test_clean_array_reads_as_clean(self):
        row = self.crawl({"a.npy": npy("<f8", b"\x00" * 8), "b.npz": npz({"x.npy": npy("<i4", b"\x00" * 4)})})
        self.assertEqual((row["numpy_files_read"], row["numpy_pickle_count"], row["numpy_malformed_count"]),
                         (2, 0, 0))
        self.assertEqual(row["dangerous_import_count"], 0)

    def test_unread_array_leaves_counts_empty_not_zero(self):
        row = self.crawl({"a.npy": npy("|O", EVIL)}, failing_paths=["a.npy"])
        self.assertEqual(row["numpy_files_read"], 0)
        self.assertIsNone(row["numpy_pickle_count"])
        self.assertIsNone(row["dangerous_import_count"])
        self.assertEqual(row["crawl_status"], "partial")

    def test_broken_npz_is_malformed(self):
        row = self.crawl({"a.npz": b"PK\x03\x04" + b"\x00" * 40})
        self.assertEqual((row["numpy_files_read"], row["numpy_malformed_count"]), (1, 1))

    def test_gguf_header_anomaly_is_counted(self):
        row = self.crawl({"m.gguf": gguf([("general.alignment", 0)])})
        self.assertEqual((row["gguf_files_read"], row["gguf_header_anomaly_count"]), (1, 1))
        row = self.crawl({"m.gguf": gguf([("general.alignment", 32)])})
        self.assertEqual((row["gguf_files_read"], row["gguf_header_anomaly_count"]), (1, 0))
        row = self.crawl({"m.gguf": gguf()}, failing_paths=["m.gguf"])
        self.assertIsNone(row["gguf_header_anomaly_count"])

    def test_keras_hdf5_lambda_layer_is_found(self):
        config = b'{"class_name": "Sequential", "config": {"layers": [{"class_name": "Lambda"}]}}'
        row = self.crawl({"m.h5": b"\x89HDF\r\n\x1a\n" + b"\x00" * 64 + config})
        self.assertEqual((row["keras_files_read"], row["keras_lambda_layer_present"]), (1, True))
        plain = b'{"class_name": "Sequential", "config": {"layers": [{"class_name": "Dense"}]}}'
        row = self.crawl({"m.h5": b"\x89HDF\r\n\x1a\n" + b"\x00" * 64 + plain})
        self.assertEqual((row["keras_files_read"], row["keras_lambda_layer_present"]), (1, False))

    def test_savedmodel_risky_operations_are_counted(self):
        row = self.crawl({"m/saved_model.pb": tf_graph("CSVDatasetV2", "RpcClient"),
                          "m/fingerprint.pb": b"\x08\x01"})
        self.assertEqual((row["tf_graph_file_count"], row["tf_graph_files_read"]), (1, 1))
        self.assertEqual((row["tf_graph_file_op_count"], row["tf_graph_network_op_count"]), (1, 1))
        row = self.crawl({"saved_model.pb": tf_graph("MatMul")})
        self.assertEqual((row["tf_graph_file_op_count"], row["tf_graph_network_op_count"]), (0, 0))

    def test_unread_graph_leaves_counts_empty_not_zero(self):
        row = self.crawl({"saved_model.pb": tf_graph("ReadFile")}, failing_paths=["saved_model.pb"])
        self.assertEqual(row["tf_graph_files_read"], 0)
        self.assertIsNone(row["tf_graph_file_op_count"])
        self.assertEqual(row["crawl_status"], "partial")

    def test_lambda_layer_in_savedmodel_keras_metadata_is_found(self):
        layers = b'\x0a\x10{"class_name": "Lambda", "config": {}}'
        row = self.crawl({"saved_model.pb": tf_graph("MatMul"), "keras_metadata.pb": layers})
        self.assertEqual((row["tf_graph_file_count"], row["keras_lambda_layer_present"]), (1, True))
        row = self.crawl({"saved_model.pb": tf_graph("MatMul"), "keras_metadata.pb": b'{"class_name": "Dense"}'})
        self.assertEqual(row["keras_lambda_layer_present"], False)


if __name__ == "__main__":
    unittest.main()
