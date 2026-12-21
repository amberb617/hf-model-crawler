import unittest

from hf_crawler.verdict import ALLOW, BLOCK, NOT_SCANNED, REVIEW, decide, review_signals

CLEAN = {"pickle_file_count": "1", "pickle_files_read": "1", "dangerous_import_count": "0",
         "keras_lambda_layer_present": "False", "tf_graph_file_op_count": "0",
         "tf_graph_network_op_count": "0", "crawl_errors": ""}


class VerdictTest(unittest.TestCase):
    def test_score_bands(self):
        self.assertEqual(decide(CLEAN, 0.29).verdict, ALLOW)
        self.assertEqual(decide(CLEAN, 0.30).verdict, REVIEW)
        self.assertEqual(decide(CLEAN, 0.69).verdict, REVIEW)
        self.assertEqual(decide(CLEAN, 0.70).verdict, BLOCK)

    def test_unread_row_is_never_allowed(self):
        unread = dict(CLEAN, pickle_files_read="0")
        self.assertEqual(decide(unread, 0.01).verdict, NOT_SCANNED)
        self.assertEqual(decide(dict(CLEAN, tf_graph_file_count="1", tf_graph_files_read="0"),
                                0.01).verdict, NOT_SCANNED)

    def test_missing_score_is_not_scanned(self):
        self.assertEqual(decide(CLEAN, None), decide(CLEAN, None))
        self.assertEqual(decide(CLEAN, None).verdict, NOT_SCANNED)
        self.assertEqual(decide(CLEAN, None).reasons, ("no_score",))

    def test_dangerous_import_blocks_whatever_the_score(self):
        self.assertEqual(decide(dict(CLEAN, dangerous_import_count="2"), 0.0).verdict, BLOCK)
        self.assertEqual(decide(dict(CLEAN, dangerous_import_count="2"), None).verdict, BLOCK)

    def test_lambda_layer_lifts_allow_to_review(self):
        result = decide(dict(CLEAN, keras_lambda_layer_present="True"), 0.02)
        self.assertEqual(result.verdict, REVIEW)
        self.assertEqual(result.reasons, ("keras_lambda_layer",))

    def test_graph_ops_lift_allow_to_review(self):
        self.assertEqual(decide(dict(CLEAN, tf_graph_file_op_count="3"), 0.02).reasons,
                         ("tf_graph_file_ops",))
        self.assertEqual(decide(dict(CLEAN, tf_graph_network_op_count="1"), 0.02).verdict, REVIEW)

    def test_review_signal_does_not_block_and_does_not_lower_a_block(self):
        row = dict(CLEAN, keras_lambda_layer_present="1", tf_graph_file_op_count="12")
        self.assertEqual(decide(row, 0.69).verdict, REVIEW)
        self.assertEqual(decide(row, 0.95).verdict, BLOCK)

    def test_empty_signal_columns_are_no_signal(self):
        row = dict(CLEAN, keras_lambda_layer_present="", tf_graph_file_op_count="",
                   tf_graph_network_op_count="")
        self.assertEqual(review_signals(row), [])
        self.assertEqual(review_signals(dict(CLEAN, keras_lambda_layer_present=False)), [])

    def test_score_outside_range_is_refused(self):
        with self.assertRaises(ValueError):
            decide(CLEAN, 1.5)
