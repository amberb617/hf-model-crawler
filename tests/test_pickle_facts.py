import collections
import os
import pickle
import unittest

from hf_crawler.pickle_facts import analyze_pickle_bytes, is_allowed_import, \
    is_dangerous_import, is_nested_loader


class RunsCommand:
    """Pickling this is safe. Only unpickling would run the command, and no test unpickles."""

    def __reduce__(self):
        return (os.system, ("echo never-run",))


class PickleFactsTest(unittest.TestCase):
    def test_plain_data_has_no_imports(self):
        facts = analyze_pickle_bytes(pickle.dumps({"a": [1, 2, 3]}), complete=True)
        self.assertEqual(facts.imports, set())
        self.assertEqual(facts.broken_streams, 0)
        self.assertFalse(facts.truncated)

    def test_allowed_import_is_listed_and_not_dangerous(self):
        facts = analyze_pickle_bytes(pickle.dumps(collections.OrderedDict(a=1)), complete=True)
        self.assertEqual(facts.imports, {"collections.OrderedDict"})
        self.assertTrue(all(is_allowed_import(name) for name in facts.imports))

    def test_command_execution_is_dangerous_in_every_protocol(self):
        for protocol in range(0, pickle.HIGHEST_PROTOCOL + 1):
            with self.subTest(protocol=protocol):
                facts = analyze_pickle_bytes(pickle.dumps(RunsCommand(), protocol=protocol), complete=True)
                self.assertEqual(len(facts.imports), 1)
                self.assertTrue(is_dangerous_import(next(iter(facts.imports))))
                self.assertGreaterEqual(facts.opcode_counts["REDUCE"], 1)

    def test_payload_then_garbage_counts_as_broken_and_keeps_the_import(self):
        payload = pickle.dumps(RunsCommand(), protocol=4)[:-1] + b"\xff\xff\xff"
        facts = analyze_pickle_bytes(payload, complete=True)
        self.assertEqual(facts.broken_streams, 1)
        self.assertTrue(any(is_dangerous_import(name) for name in facts.imports))

    def test_cut_off_buffer_is_truncated_not_broken(self):
        whole = pickle.dumps({"key": "v" * 5000}, protocol=4)
        facts = analyze_pickle_bytes(whole[:200], complete=False)
        self.assertTrue(facts.truncated)
        self.assertEqual(facts.broken_streams, 0)

    def test_raw_tensor_bytes_after_the_pickles_are_ignored(self):
        data = pickle.dumps(1, protocol=2) + pickle.dumps(collections.OrderedDict(), protocol=2) + b"\x00" * 64
        facts = analyze_pickle_bytes(data, complete=True)
        self.assertEqual(facts.imports, {"collections.OrderedDict"})
        self.assertEqual(facts.broken_streams, 0)

    def test_import_rules(self):
        self.assertTrue(is_dangerous_import("builtins.eval"))
        self.assertFalse(is_dangerous_import("builtins.set"))
        self.assertTrue(is_allowed_import("torch._utils._rebuild_tensor_v2"))
        self.assertFalse(is_allowed_import("somepkg.thing"))
        self.assertFalse(is_dangerous_import("somepkg.thing"))
        self.assertTrue(is_nested_loader("torch.load"))
        self.assertFalse(is_allowed_import("torch.load"))

    def test_getattr_alone_is_outside_the_allowlist_but_not_dangerous(self):
        for name in ("builtins.getattr", "__builtin__.getattr"):
            self.assertFalse(is_dangerous_import(name))
            self.assertFalse(is_allowed_import(name))

    def test_partial_and_simple_namespace_alone_are_not_dangerous(self):
        for name in ("functools.partial", "types.SimpleNamespace"):
            self.assertFalse(is_dangerous_import(name))
            self.assertFalse(is_allowed_import(name))
        self.assertTrue(is_dangerous_import("functools.reduce"))
        self.assertTrue(is_dangerous_import("types.FunctionType"))

    def test_partial_does_not_hide_a_dangerous_module(self):
        imports = {"functools.partial", "os.system"}
        self.assertEqual(sum(1 for name in imports if is_dangerous_import(name)), 1)

    def test_getattr_does_not_hide_a_dangerous_module(self):
        imports = {"builtins.getattr", "os.system"}
        self.assertEqual(sum(1 for name in imports if is_dangerous_import(name)), 1)


if __name__ == "__main__":
    unittest.main()
