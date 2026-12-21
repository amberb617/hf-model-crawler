"""Turn one crawled row and its model score into a verdict.

The decision uses only the row and the score it is given. It calls no outside
system. Order of the steps, first match wins:

  1. Files that can carry code were there but none was read: "not_scanned".
     A row we could not read never gets "allow".
  2. A pickle imports a name on the dangerous list: "block".
  3. No score was given: "not_scanned".
  4. The score decides: 0.70 and up "block", 0.30 and up "review", else "allow".
  5. A review signal lifts "allow" to "review". It never lowers a verdict.

Review signals are facts that honest models also have, so they must not block
on their own: a Keras Lambda layer (it holds Python code), and TensorFlow graph
ops that read or write files or open a network connection. The model is not
given these facts as inputs; this rule is the only place they act.
"""
from dataclasses import dataclass

RULE_VERSION = "1"

ALLOW = "allow"
REVIEW = "review"
BLOCK = "block"
NOT_SCANNED = "not_scanned"

BLOCK_SCORE = 0.70
REVIEW_SCORE = 0.30

# Columns the rule owns. A model must not be trained on them.
REVIEW_SIGNAL_COLUMNS = ("keras_lambda_layer_present", "tf_graph_file_op_count",
                         "tf_graph_network_op_count")
_READABLE_KINDS = ("pickle", "numpy", "tf_graph")
_TRUE_TEXT = ("true", "1", "1.0")


@dataclass(frozen=True)
class Verdict:
    verdict: str
    reasons: tuple
    rule_version: str = RULE_VERSION


def _count(value):
    return int(float(value)) if value not in ("", None) else 0


def _is_set(value):
    if isinstance(value, str) and value.strip().lower() in _TRUE_TEXT:
        return True
    return value is True or (not isinstance(value, (str, bool)) and bool(value))


def could_not_read(row):
    """True when the files that can carry code were there but we read none."""
    if "magic:" in (row.get("crawl_errors") or ""):
        return True
    for kind in _READABLE_KINDS:
        if _count(row.get(f"{kind}_file_count")) > 0 and _count(row.get(f"{kind}_files_read")) == 0:
            return True
    return False


def review_signals(row):
    """Names of the review signals this row has, in a fixed order."""
    found = []
    if _is_set(row.get("keras_lambda_layer_present")):
        found.append("keras_lambda_layer")
    if _count(row.get("tf_graph_file_op_count")) > 0:
        found.append("tf_graph_file_ops")
    if _count(row.get("tf_graph_network_op_count")) > 0:
        found.append("tf_graph_network_ops")
    return found


def _score_band(score):
    if score >= BLOCK_SCORE:
        return BLOCK
    return REVIEW if score >= REVIEW_SCORE else ALLOW


def decide(row, score):
    """Verdict for one row. `score` is the model's probability, or None."""
    if could_not_read(row):
        return Verdict(NOT_SCANNED, ("could_not_read",))
    if _count(row.get("dangerous_import_count")) > 0:
        return Verdict(BLOCK, ("dangerous_import",))
    if score is None:
        return Verdict(NOT_SCANNED, ("no_score",))
    if not 0.0 <= score <= 1.0:
        raise ValueError(f"score must be between 0 and 1, got {score!r}")
    band = _score_band(score)
    signals = review_signals(row)
    if band == BLOCK:
        return Verdict(BLOCK, ("model_score",))
    if signals:
        return Verdict(REVIEW, tuple(signals) + (("model_score",) if band == REVIEW else ()))
    return Verdict(band, ("model_score",))
