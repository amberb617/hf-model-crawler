import io
import os
import pickle
import unittest
import zipfile
from datetime import datetime, timezone

from hf_crawler.http_client import Failure
from hf_crawler.repo_row import crawl_repo, metadata_row, scanner_flag
from hf_crawler.schema import COLUMNS

NOW = datetime(2026, 12, 19, tzinfo=timezone.utc)


class RunsCommand:
    def __reduce__(self):
        return (os.system, ("echo never-run",))


def torch_zip(obj):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("archive/data.pkl", pickle.dumps(obj, protocol=2))
        archive.writestr("archive/data/0", b"\x00" * 128)
    return buffer.getvalue()


class FakeClient:
    """Stands in for HfClient: serves canned API answers and file bytes."""

    def __init__(self, files, detail_extra=None, failing_paths=()):
        self.files = files
        self.failing_paths = set(failing_paths)
        self.detail = {
            "sha": "abc123", "author": "someone", "createdAt": "2026-12-09T00:00:00.000Z",
            "lastModified": "2026-12-18T00:00:00.000Z", "downloads": 12, "likes": 1,
            "gated": False, "tags": [], "config": {}, "spaces": [],
            "siblings": [{"rfilename": name, "size": len(data)} for name, data in files.items()],
            **(detail_extra or {}),
        }

    def get_json(self, path, params=None):
        if path == "models/someone/model":
            return self.detail, {}
        if path.startswith("models/someone/model/commits/"):
            return [], {"x-total-count": "3"}
        if path == "users/someone/overview":
            return {"createdAt": "2026-12-01T00:00:00.000Z", "numModels": 2, "numFollowers": 0}, {}
        return Failure("http_404")

    def get_file_range(self, repo_id, revision, path, start, end):
        if path in self.failing_paths:
            return Failure("timeout")
        return self.files[path][start:end + 1]


class CrawlRepoTest(unittest.TestCase):
    def crawl(self, client):
        return crawl_repo(client, "someone/model", NOW, {})

    def test_row_has_exactly_the_schema_columns(self):
        row = self.crawl(FakeClient({"README.md": b"# hi"}))
        self.assertEqual(list(row), COLUMNS)
        self.assertEqual(row["crawl_status"], "ok")
        self.assertEqual(row["repo_age_days"], 10)
        self.assertEqual(row["commit_count"], 3)
        self.assertEqual(row["publisher_type"], "user")
        self.assertEqual(row["publisher_account_age_days"], 18)

    def test_malicious_torch_zip_is_read_through_range_requests(self):
        row = self.crawl(FakeClient({"pytorch_model.bin": torch_zip(RunsCommand())}))
        self.assertEqual(row["pickle_files_read"], 1)
        self.assertEqual(row["dangerous_import_count"], 1)
        self.assertEqual(row["pickle_bytes_not_read"], 0)
        self.assertTrue(row["pickle_without_safetensors_twin"])

    def test_clean_repo_scores_zero_not_empty(self):
        row = self.crawl(FakeClient({"model.safetensors": (2).to_bytes(8, "little") + b"{}"}))
        self.assertEqual(row["dangerous_import_count"], 0)
        self.assertEqual(row["pickle_imports"], "")
        self.assertTrue(row["safetensors_only"])
        self.assertIs(row["keras_lambda_layer_present"], False)

    def test_unreadable_pickle_leaves_facts_empty_and_marks_partial(self):
        data = torch_zip(RunsCommand())
        row = self.crawl(FakeClient({"pytorch_model.bin": data}, failing_paths=["pytorch_model.bin"]))
        self.assertEqual(row["crawl_status"], "partial")
        self.assertEqual(row["pickle_files_read"], 0)
        self.assertEqual(row["pickle_bytes_not_read"], len(data))
        self.assertIsNone(row["dangerous_import_count"])
        self.assertIsNone(row["broken_stream_count"])

    def test_seven_zip_named_as_torch_file_is_a_mismatch_and_not_read(self):
        row = self.crawl(FakeClient({"model.pt": b"7z\xbc\xaf\x27\x1c" + b"\0" * 64}))
        self.assertEqual(row["extension_magic_mismatch_count"], 1)
        self.assertEqual(row["pickle_files_read"], 0)
        self.assertIsNone(row["dangerous_import_count"])

    def test_other_binary_behind_bin_extension_is_checked_and_clean(self):
        row = self.crawl(FakeClient({"weights.bin": b"\x00\x01\x02\x03" * 64}))
        self.assertEqual(row["pickle_files_read"], 1)
        self.assertEqual(row["pickle_bytes_not_read"], 0)
        self.assertEqual(row["dangerous_import_count"], 0)
        self.assertEqual(row["broken_stream_count"], 0)

    def test_headerless_pickle_behind_bin_extension_is_still_caught(self):
        row = self.crawl(FakeClient({"weights.bin": pickle.dumps(RunsCommand(), protocol=0)}))
        self.assertEqual(row["dangerous_import_count"], 1)

    def test_remote_code_and_chat_template(self):
        extra = {"config": {"auto_map": {"AutoModel": "m.M"},
                            "tokenizer_config": {"chat_template": "{{ x.__class__ }}"}}}
        row = self.crawl(FakeClient({"README.md": b"x"}, detail_extra=extra))
        self.assertTrue(row["requires_remote_code"])
        self.assertEqual(row["chat_template_suspicious_construct_count"], 1)

    def test_failed_detail_gives_a_failed_row(self):
        client = FakeClient({})
        client.get_json = lambda path, params=None: Failure("http_404")
        row = self.crawl(client)
        self.assertEqual(row["crawl_status"], "failed")
        self.assertIsNone(row["downloads_30d"])


class MetadataRowTest(unittest.TestCase):
    LISTED = {
        "id": "someone/model", "author": "someone", "sha": "abc123", "downloads": 7, "likes": 0,
        "createdAt": "2026-12-09T00:00:00.000Z", "lastModified": "2026-12-18T00:00:00.000Z",
        "gated": False, "tags": ["custom_code"], "config": {},
        "siblings": [{"rfilename": "pytorch_model.bin"}, {"rfilename": "README.md"}],
    }

    def test_file_content_columns_stay_empty(self):
        row = metadata_row(self.LISTED, NOW)
        self.assertEqual(list(row), COLUMNS)
        self.assertEqual(row["crawl_status"], "metadata")
        self.assertEqual(row["pickle_file_count"], 1)
        self.assertTrue(row["pickle_without_safetensors_twin"])
        self.assertTrue(row["requires_remote_code"])
        for column in ("pickle_bytes", "total_bytes", "spaces_using_count", "dangerous_import_count",
                       "pickle_files_read", "extension_magic_mismatch_count", "model_card_text",
                       "commit_count", "publisher_type", "keras_lambda_layer_present"):
            self.assertIsNone(row[column], column)


class ScannerFlagTest(unittest.TestCase):
    def status(self, done, levels):
        return {"securityRepoStatus": {"scansDone": done, "filesWithIssues": [{"path": "f", "level": l} for l in levels]}}

    def test_worst_level_wins(self):
        self.assertEqual(scanner_flag(self.status(True, ["caution", "unsafe", "suspicious"])), "unsafe")
        self.assertEqual(scanner_flag(self.status(True, ["caution", "suspicious"])), "suspicious")

    def test_finished_scan_with_no_issue_is_none_found(self):
        self.assertEqual(scanner_flag(self.status(True, [])), "none")

    def test_unfinished_or_missing_scan_is_not_a_clean_answer(self):
        self.assertIsNone(scanner_flag(self.status(False, [])))
        self.assertIsNone(scanner_flag({}))
        self.assertIsNone(scanner_flag({"securityRepoStatus": {"scansDone": True}}))

    def test_unknown_level_is_kept_by_name(self):
        self.assertEqual(scanner_flag(self.status(True, ["brand-new"])), "brand-new")

    def test_crawl_fills_the_flag(self):
        client = FakeClient({"README.md": b"# hi"}, self.status(True, ["caution"]))
        self.assertEqual(crawl_repo(client, "someone/model", NOW, {})["hf_scanner_flag"], "caution")

    def test_crawl_leaves_the_flag_empty_without_a_scan(self):
        row = crawl_repo(FakeClient({"README.md": b"# hi"}), "someone/model", NOW, {})
        self.assertIsNone(row["hf_scanner_flag"])


if __name__ == "__main__":
    unittest.main()
