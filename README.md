# hf-model-crawler

**Can you spot a malicious model on Hugging Face without ever loading it?**

A weekend experiment. This repo reads a few bytes of each model file, turns them into plain facts,
and gives every repo a verdict: `allow`, `review` or `block`.

- It never downloads full weights.
- It never unpickles or runs anything.
- The crawler has no dependencies. Python 3.11 or newer.
- The model that scores the facts is about 1 MB and runs on a laptop CPU.

## The result

Tested on 13,336 Hugging Face repos. Every score below comes from a model that never saw that
publisher during training.

| | Blocked | Sent to review | Allowed |
|---|---|---|---|
| 237 repos known to be malicious | 185 | 21 | 31 |
| 8,266 repos believed to be benign | 3 | 21 | 8,242 |

So 206 of 237 known-bad repos are stopped or flagged, and 3 of 8,266 benign repos are wrongly blocked.

A plain "does the pickle import something dangerous" rule catches 145 of the 237. The other 61 that
are stopped or flagged have no such import.

## Three things that surprised me

1. **A Keras Lambda layer looks like proof, and is not.** A Lambda layer holds Python code, and many
   proof-of-concept attacks use one. Many honest models use one too. An earlier model blocked 19 of
   20 normal TensorFlow repos that had a Lambda layer. Now it only sends a repo to `review`.
2. **Take a fact away and the model finds a stand-in.** After the Lambda fact was removed, the model
   started to treat "has Keras files" as a warning sign. That is where two of the three false alarms
   come from.
3. **Not only pickle.** A NumPy `.npy` file can hold a pickle. A GGUF header can hold values that
   crash a loader. A TensorFlow graph can hold operations that read files, write files or open
   network connections. All of these show up in the first bytes of the file.

## Try it

Crawl a few repos. Put one repo id per line in `repos.txt`, then:

```bash
python3 -m hf_crawler --repos repos.txt --out hf_models.csv
```

Or crawl the 100 most downloaded models:

```bash
python3 -m hf_crawler --top 100 --out hf_models.csv
```

Score the table. The model bundle needs NumPy, so give it its own environment:

```bash
unzip model/hf_verdict_v6_standard.zip -d bundle
python3 -m venv .venv && .venv/bin/pip install -r bundle/requirements.txt
python3 tools/score_table.py rows --table hf_models.csv --out rows.json
.venv/bin/python bundle/predict.py --format npz rows.json > pred.json
python3 tools/score_table.py verdicts --table hf_models.csv --predictions pred.json --out verdicts.csv
```

`verdicts.csv` has one line per repo: the verdict, the reason, and the score.

A crawl takes about 15 to 20 seconds per repo. Set `HF_TOKEN` in the environment for higher rate
limits and gated repos. Do not put the token in a file.

## How a verdict is decided

The steps are in `hf_crawler/verdict.py`. First match wins:

1. Files that can carry code were there, but none could be read: `not_scanned`. A repo that could
   not be read is never shown as `allow`.
2. A pickle imports a name on the dangerous list: `block`.
3. The model score decides: 0.70 and up `block`, 0.30 and up `review`, else `allow`.
4. A Keras Lambda layer, or a risky TensorFlow graph operation, lifts `allow` to `review`. It never
   blocks alone.

## What is read inside the files

- **Pickle files** (`.bin`, `.pt`, `.pth`, `.pkl`, `.ckpt`, `.joblib` and others), also inside
  PyTorch zip files: the imports and opcodes. The stream is decoded, never run.
- **NumPy files** (`.npy`, `.npz`): an array of Python objects holds a pickle. It is read the same way.
- **GGUF files**: the header only. Values the file cannot hold, or that crash a loader, are counted.
- **TensorFlow graph files** (`.pb`): the first 8 MB, searched for operations that read files, write
  files or open network connections. A Lambda layer in `keras_metadata.pb` is also found.
- **Keras files** (`.keras`, `.h5`): searched for a Lambda layer.
- **Not read yet**: ONNX, OpenVINO, ExecuTorch (`.pte`, `.pt2`) and TorchServe (`.mar`).

The columns and their order are in `hf_crawler/schema.py`. An empty cell means "not collected" or
"could not read". It never means zero.

## Please read before you trust it

- **The bad examples are mostly researcher proofs of concept**, not attacks found in the wild. Real
  attackers may look different.
- **Most "benign" labels are assumptions.** A repo counts as benign when the Hub's own scanner
  passed it and no public source objects. Only a small part was checked by hand.
- **31 known-bad repos still get `allow`.** Almost half of them (14) have no pickle or NumPy file at all,
  so these readers see nothing in them.
- **A pickle that uses memo tricks can hide an import** from the reader.
- **At most 25 model files per repo are opened.**
- **Use it to decide what to look at first.** Do not use it as the only check before you load a model.

The training data and the lists of labeled repos are not in this repo.

## More crawler options

- `--newest N`: also crawl the top N models created in the last `--max-age-days` (default 30),
  ranked by `--newest-by` (`likes`, `downloads` or `trending`).
- `--metadata-only --top 0`: one row for every public model, from the list endpoint only. About
  10 seconds per 1,000 models. No file is read, so the file facts stay empty.
- `--workers N`: repos crawled at the same time (default 4).
- `--cache FILE`: finished rows are saved here. A stopped run resumes from it.
- `--indicators FILE`: your own list of bad hosts and IPs, one per line. Matches in the model card
  and chat templates are counted.

## Tests

```bash
python3 -m unittest discover -s tests -t .
```

## Credits

The scoring model was trained with [19th](https://19th.com). The bundle in `model/` carries its own
Apache-2.0 license file.

## License

The code in this repo is under the MIT license, see `LICENSE`. The model bundle in `model/` keeps
its own Apache-2.0 license.

## Trade notes

If you work on model supply-chain security, or you just want to play with this, open an issue or
send me a message. I would like to know which malicious models this misses.
