import unittest

from hf_crawler.file_facts import RepoFile, detect_container, files_to_inspect, \
    has_keras_lambda, is_magic_mismatch, pickle_without_safetensors_twin, summarize_formats
from datetime import datetime, timezone

from hf_crawler.http_client import next_page_url
from hf_crawler.text_facts import clean_card_text, count_indicator_matches, \
    count_suspicious_template_constructs, edit_distance, is_recent, nearest_more_popular_name_distance


class ContainerTest(unittest.TestCase):
    def test_detects_known_containers(self):
        self.assertEqual(detect_container(b"PK\x03\x04" + b"\0" * 12), "zip")
        self.assertEqual(detect_container(b"7z\xbc\xaf\x27\x1c" + b"\0" * 10), "7z")
        self.assertEqual(detect_container(b"GGUF" + b"\0" * 12), "gguf")
        self.assertEqual(detect_container(b"\x80\x04" + b"\0" * 14), "pickle")
        self.assertEqual(detect_container((120).to_bytes(8, "little") + b'{"a":1}'), "safetensors")
        self.assertEqual(detect_container(b"\0" * 16), "unknown")

    def test_seven_zip_in_a_torch_file_is_a_mismatch(self):
        self.assertTrue(is_magic_mismatch("pickle", "7z"))
        self.assertFalse(is_magic_mismatch("pickle", "zip"))
        self.assertFalse(is_magic_mismatch("pickle", "unknown"))
        self.assertTrue(is_magic_mismatch("safetensors", "pickle"))
        self.assertFalse(is_magic_mismatch("onnx", "zip"))


class FormatTest(unittest.TestCase):
    FILES = [RepoFile("model.safetensors", 10), RepoFile("pytorch_model.bin", 20),
             RepoFile("extra/weights.pt", 5), RepoFile("run.py", 1), RepoFile("README.md", 3)]

    def test_counts_and_bytes(self):
        counts, sizes = summarize_formats(self.FILES)
        self.assertEqual((counts["pickle"], sizes["pickle"]), (2, 25))
        self.assertEqual(counts["safetensors"], 1)
        self.assertEqual(counts["script"], 1)

    def test_twin_is_checked_per_folder(self):
        self.assertTrue(pickle_without_safetensors_twin(self.FILES))
        self.assertFalse(pickle_without_safetensors_twin(self.FILES[:2]))

    def test_pickles_are_inspected_first_and_the_limit_holds(self):
        chosen = files_to_inspect(self.FILES, 2)
        self.assertEqual([f.path for f in chosen], ["extra/weights.pt", "pytorch_model.bin"])

    def test_keras_lambda(self):
        self.assertTrue(has_keras_lambda('{"class_name": "Lambda", "config": {}}'))
        self.assertFalse(has_keras_lambda('{"class_name": "Dense"}'))


class TextTest(unittest.TestCase):
    def test_normal_chat_template_is_clean(self):
        template = "{% for m in messages %}{{ raise_exception('x') }}{{ m['content'] }}{% endfor %}"
        self.assertEqual(count_suspicious_template_constructs(template), 0)

    def test_dunder_text_and_prose_are_not_counted(self):
        template = "{% if x == '__sentinel__' %}Use the system (default) prompt{% endif %}"
        self.assertEqual(count_suspicious_template_constructs(template), 0)

    def test_index_and_attr_filter_escapes_are_counted(self):
        self.assertEqual(count_suspicious_template_constructs("{{ x['__globals__'] }}"), 1)
        self.assertEqual(count_suspicious_template_constructs("{{ x|attr('y') }}"), 1)

    def test_template_escape_is_counted(self):
        template = "{{ cycler.__init__.__globals__.os.popen('id').read() }}"
        self.assertGreaterEqual(count_suspicious_template_constructs(template), 3)

    def test_indicator_matches_host_and_subdomain_only(self):
        text = "see http://cdn.evil.example/x and 10.1.2.3 and notevil.example.org"
        self.assertEqual(count_indicator_matches(text, {"evil.example", "10.1.2.3"}), 2)

    def test_card_text_is_one_line_and_cut(self):
        self.assertEqual(clean_card_text("a\n\n b\tc", 4), "a b ")

    def test_edit_distance(self):
        self.assertEqual(edit_distance("bert-base", "bert-base", 8), 0)
        self.assertEqual(edit_distance("bert-base", "bert-bose", 8), 1)
        self.assertEqual(edit_distance("a", "zzzzzzzzzzzz", 8), 8)

    def test_nearest_name_skips_same_publisher_and_less_popular(self):
        others = [("bert-base", "google", 100), ("bert-bose", "me", 5), ("bert-basf", "small", 1)]
        self.assertEqual(nearest_more_popular_name_distance("bert-bose", "me", 5, others, 8), 1)
        self.assertIsNone(nearest_more_popular_name_distance("bert-base", "google", 100, others, 8))


class RecentTest(unittest.TestCase):
    NOW = datetime(2026, 12, 19, tzinfo=timezone.utc)

    def test_age_window(self):
        self.assertTrue(is_recent("2026-11-19T00:00:00.000Z", self.NOW, 30))
        self.assertFalse(is_recent("2026-11-18T00:00:00.000Z", self.NOW, 30))
        self.assertFalse(is_recent(None, self.NOW, 30))
        self.assertFalse(is_recent("not a date", self.NOW, 30))


class LinkHeaderTest(unittest.TestCase):
    def test_next_page(self):
        self.assertEqual(next_page_url({"link": '<https://x/api/models?cursor=a>; rel="next"'}),
                         "https://x/api/models?cursor=a")
        self.assertIsNone(next_page_url({}))


if __name__ == "__main__":
    unittest.main()
