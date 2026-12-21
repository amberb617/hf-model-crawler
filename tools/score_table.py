"""Score a crawled table with the model bundle and the verdict rule.

Two steps, because the model bundle runs in its own Python environment:

  python3 tools/score_table.py rows --table hf_models.csv --out rows.json
  (run the bundle's predict.py on rows.json, see the README)
  python3 tools/score_table.py verdicts --table hf_models.csv --predictions pred.json --out verdicts.csv

A row that could not be read is sent to the model with empty values, and the
verdict step gives it "not_scanned" whatever score comes back.
"""
import argparse
import csv
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from hf_crawler.verdict import RULE_VERSION, could_not_read, decide  # noqa: E402

csv.field_size_limit(10**9)
DEFAULT_INPUTS = pathlib.Path(__file__).resolve().parent.parent / "model" / "input_columns_v6.json"
OUTPUT_COLUMNS = ["repo_id", "verdict", "verdict_reasons", "rule_version", "score"]


def model_value(text):
    """A table cell as the model expects it: a number, or None for an empty cell."""
    if text in ("", None):
        return None
    if text in ("True", "False"):
        return int(text == "True")
    number = float(text)
    return int(number) if number == int(number) else number


def model_rows(table_rows, inputs):
    return [{name: model_value(row.get(name)) for name in inputs} for row in table_rows]


def verdict_rows(table_rows, scores):
    if len(scores) != len(table_rows):
        raise ValueError(f"{len(table_rows)} table rows but {len(scores)} predictions")
    out = []
    for row, score in zip(table_rows, scores):
        result = decide(row, None if could_not_read(row) else score)
        shown = "" if result.verdict == "not_scanned" else f"{score:.4f}"
        out.append([row["repo_id"], result.verdict, "|".join(result.reasons), RULE_VERSION, shown])
    return out


def read_table(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    steps = parser.add_subparsers(dest="step", required=True)
    rows = steps.add_parser("rows")
    rows.add_argument("--table", required=True)
    rows.add_argument("--inputs", default=str(DEFAULT_INPUTS))
    rows.add_argument("--out", required=True)
    verdicts = steps.add_parser("verdicts")
    verdicts.add_argument("--table", required=True)
    verdicts.add_argument("--predictions", required=True)
    verdicts.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    table = read_table(args.table)
    if args.step == "rows":
        with open(args.inputs) as handle:
            inputs = json.load(handle)
        with open(args.out, "w") as handle:
            json.dump(model_rows(table, inputs), handle)
    else:
        with open(args.predictions) as handle:
            scores = [item["event_probability"] for item in json.load(handle)["predictions"]]
        with open(args.out, "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(OUTPUT_COLUMNS)
            writer.writerows(verdict_rows(table, scores))
    print(f"wrote {len(table)} rows to {args.out}")


if __name__ == "__main__":
    main()
