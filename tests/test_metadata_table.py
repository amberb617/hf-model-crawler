import csv
import os
import tempfile
import unittest
from datetime import datetime, timezone

from hf_crawler.cli import write_metadata_table
from hf_crawler.http_client import Failure
from hf_crawler.schema import COLUMNS

NOW = datetime(2026, 12, 19, tzinfo=timezone.utc)
PAGE_2 = "https://huggingface.co/api/models?cursor=two"


def model(name):
    return {"id": f"org/{name}", "author": "org", "sha": "s", "downloads": 1, "siblings": []}


class PagedClient:
    request_count = 0

    def __init__(self, fail_second_page=False):
        self.fail_second_page = fail_second_page

    def get_json_url(self, url):
        if url == PAGE_2:
            if self.fail_second_page:
                return Failure("timeout")
            return [model("c"), "not-a-model", {"id": "bad id!"}], {}
        return [model("a"), model("b")], {"link": f'<{PAGE_2}>; rel="next"'}


class MetadataTableTest(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.out = os.path.join(self.folder.name, "meta.csv")

    def rows(self):
        with open(self.out, newline="") as handle:
            return list(csv.DictReader(handle))

    def write(self, client, count=None, labels=None):
        return write_metadata_table(client, count, self.out, labels or {}, now=lambda: NOW)

    def test_writes_all_pages_and_skips_bad_entries(self):
        self.assertEqual(self.write(PagedClient(), labels={"org/b": 1}), 0)
        rows = self.rows()
        self.assertEqual([r["repo_id"] for r in rows], ["org/a", "org/b", "org/c"])
        self.assertEqual(list(rows[0]), COLUMNS)
        self.assertEqual([r["is_malicious"] for r in rows], ["", "1", ""])
        self.assertFalse(os.path.exists(self.out + ".cursor"))

    def test_count_limit(self):
        self.write(PagedClient(), count=1)
        self.assertEqual([r["repo_id"] for r in self.rows()], ["org/a"])

    def test_failed_page_reports_and_a_rerun_resumes_without_duplicates(self):
        self.assertEqual(self.write(PagedClient(fail_second_page=True)), 1)
        self.assertEqual(len(self.rows()), 2)
        self.assertTrue(os.path.exists(self.out + ".cursor"))
        self.assertEqual(self.write(PagedClient()), 0)
        self.assertEqual([r["repo_id"] for r in self.rows()], ["org/a", "org/b", "org/c"])


if __name__ == "__main__":
    unittest.main()
