import json
import os
import tempfile
import unittest
from datetime import datetime, timezone

from hf_crawler import cli
from hf_crawler.http_client import Failure
from hf_crawler.schema import COLUMNS

NOW = datetime(2026, 12, 19, tzinfo=timezone.utc)
OLD, NEW = "2024-01-01T00:00:00.000Z", "2026-12-10T00:00:00.000Z"


class ListClient:
    def __init__(self, pages):
        self.pages = pages
        self.calls = 0

    def get_json_url(self, url):
        page = self.pages[self.calls]
        self.calls += 1
        more = self.calls < len(self.pages)
        return page, ({"link": '<https://huggingface.co/api/models?cursor=x>; rel="next"'} if more else {})


class NewestPopularTest(unittest.TestCase):
    def test_keeps_recent_models_in_download_order_and_stops_at_count(self):
        pages = [[{"id": "a/old", "createdAt": OLD}, {"id": "a/new1", "createdAt": NEW}],
                 [{"id": "a/new2", "createdAt": NEW}, {"id": "a/new3", "createdAt": NEW}],
                 [{"id": "a/never-reached", "createdAt": NEW}]]
        client = ListClient(pages)
        self.assertEqual(cli.list_newest_popular_repo_ids(client, 2, 30, NOW), ["a/new1", "a/new2"])
        self.assertEqual(client.calls, 2)

    def test_list_failure_is_returned(self):
        client = ListClient([])
        client.get_json_url = lambda url: Failure("timeout")
        self.assertEqual(cli.list_newest_popular_repo_ids(client, 2, 30, NOW), Failure("timeout"))


class CrawlAllTest(unittest.TestCase):
    def test_parallel_crawl_keeps_order_uses_cache_and_does_not_cache_failures(self):
        def fake_crawl(client, repo_id, now, publishers, indicators):
            row = dict.fromkeys(COLUMNS)
            row.update(repo_id=repo_id, crawl_status="failed" if repo_id == "a/bad" else "ok", crawl_errors="")
            return row

        original, cli.crawl_repo = cli.crawl_repo, fake_crawl
        self.addCleanup(setattr, cli, "crawl_repo", original)
        with tempfile.TemporaryDirectory() as folder:
            cache = os.path.join(folder, "cache.jsonl")
            cached_row = dict.fromkeys(COLUMNS)
            cached_row.update(repo_id="a/cached", crawl_status="partial")
            with open(cache, "w") as handle:
                handle.write(json.dumps(cached_row) + "\n")
            ids = ["a/one", "a/cached", "a/bad", "a/two"]
            rows = cli._crawl_all(None, ids, cache, None, workers=3)
            self.assertEqual([r["repo_id"] for r in rows], ids)
            self.assertEqual([r["crawl_status"] for r in rows], ["ok", "partial", "failed", "ok"])
            with open(cache) as handle:
                saved = {json.loads(line)["repo_id"] for line in handle}
            self.assertEqual(saved, {"a/cached", "a/one", "a/two"})


if __name__ == "__main__":
    unittest.main()
