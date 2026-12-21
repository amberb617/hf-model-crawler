import unittest

from tools.score_table import model_rows, model_value, verdict_rows

ROW = {"repo_id": "a/b", "pickle_file_count": "1", "pickle_files_read": "1",
       "dangerous_import_count": "0", "keras_lambda_layer_present": "False", "crawl_errors": ""}


class ScoreTableTest(unittest.TestCase):
    def test_empty_cell_is_none_not_zero(self):
        self.assertIsNone(model_value(""))
        self.assertEqual(model_value("0"), 0)
        self.assertEqual(model_value("True"), 1)
        self.assertEqual(model_value("2.5"), 2.5)

    def test_model_rows_keep_only_the_inputs(self):
        self.assertEqual(model_rows([ROW], ["pickle_file_count", "gguf_file_count"]),
                         [{"pickle_file_count": 1, "gguf_file_count": None}])

    def test_verdicts(self):
        unread = dict(ROW, repo_id="c/d", pickle_files_read="0")
        out = verdict_rows([ROW, dict(ROW, keras_lambda_layer_present="True"), unread], [0.9, 0.1, 0.0])
        self.assertEqual([r[1] for r in out], ["block", "review", "not_scanned"])
        self.assertEqual(out[2][4], "")

    def test_row_count_must_match(self):
        with self.assertRaises(ValueError):
            verdict_rows([ROW], [0.1, 0.2])
