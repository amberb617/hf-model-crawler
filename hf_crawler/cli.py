"""Entry point. Reads arguments, files and the environment; checks them here."""

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
import json
import os
import re
import sys
from datetime import datetime, timezone

from .http_client import Failure, HfClient, api_url, next_page_url
from .repo_row import LIST_FIELDS, crawl_repo, metadata_row, scanner_flag
from .schema import COLUMNS
from .text_facts import is_recent, nearest_more_popular_name_distance

REPO_ID = re.compile(r"^[\w.\-]+(/[\w.\-]+)?$")
TYPOSQUAT_LIMIT = 8
PAGE_SIZE = 1000
NEWEST_MAX_PAGES = 300
NEWEST_RANKINGS = {"likes": "likes", "downloads": "downloads", "trending": "trendingScore"}
NAME_COMPARE_TOP = 1000
METADATA_PAGE_SIZE = 1000


def main(argv):
    args = _parse_args(argv)
    client = HfClient(token=os.environ.get("HF_TOKEN") or None)

    if args.metadata_only:
        labels = _read_labels(args.labels) if args.labels else {}
        return write_metadata_table(client, args.top or None, args.out, labels)

    repo_ids = []
    if args.top:
        top = list_top_repo_ids(client, args.top)
        if isinstance(top, Failure):
            print(f"error: could not list top models ({top.code})", file=sys.stderr)
            return 2
        repo_ids.extend(top)
    if args.newest:
        newest = list_newest_popular_repo_ids(client, args.newest, args.max_age_days,
                                              datetime.now(timezone.utc), args.newest_by)
        if isinstance(newest, Failure):
            print(f"error: could not list newest models ({newest.code})", file=sys.stderr)
            return 2
        print(f"found {len(newest)} models created in the last {args.max_age_days} days", file=sys.stderr)
        repo_ids.extend(newest)
    if args.repos:
        repo_ids.extend(_read_repo_ids(args.repos))
    repo_ids = list(dict.fromkeys(repo_ids))
    if not repo_ids:
        print("error: nothing to crawl; pass --top N, --newest N or --repos FILE", file=sys.stderr)
        return 2

    labels = _read_labels(args.labels) if args.labels else {}
    indicators = _read_indicators(args.indicators) if args.indicators else None
    rows = _crawl_all(client, repo_ids, args.cache, indicators, args.workers)
    if args.refresh_scanner_flag:
        _refresh_scanner_flags(client, rows, args.cache, args.workers)
    _add_name_distances(rows)
    for row in rows:
        row["is_malicious"] = labels.get(row["repo_id"])
    _write_csv(args.out, rows)

    statuses = [row["crawl_status"] for row in rows]
    print(f"wrote {len(rows)} rows to {args.out}: "
          f"{statuses.count('ok')} ok, {statuses.count('partial')} partial, "
          f"{statuses.count('failed')} failed; {client.request_count} requests", file=sys.stderr)
    return 0


def _parse_args(argv):
    parser = argparse.ArgumentParser(prog="hf_crawler", description=__doc__)
    parser.add_argument("--top", type=int, default=0, help="crawl the N most downloaded models")
    parser.add_argument("--newest", type=int, default=0,
                        help="also crawl the N most downloaded models created in the last --max-age-days")
    parser.add_argument("--max-age-days", type=int, default=30)
    parser.add_argument("--newest-by", choices=sorted(NEWEST_RANKINGS), default="likes",
                        help="how --newest ranks recent models (default: likes)")
    parser.add_argument("--workers", type=int, default=4, help="repos crawled at the same time")
    parser.add_argument("--repos", help="text file with one repo id per line")
    parser.add_argument("--labels", help="CSV with columns repo_id,is_malicious (1 or 0)")
    parser.add_argument("--indicators", help="text file with one bad host or IP per line")
    parser.add_argument("--metadata-only", action="store_true",
                        help="fast mode: rows from the list endpoint only, no file reads; "
                             "with --top 0 it covers every public model")
    parser.add_argument("--out", default="hf_models.csv")
    parser.add_argument("--refresh-scanner-flag", action="store_true",
                        help="look up the Hub scanner flag for cached rows that have none")
    parser.add_argument("--cache", default="crawl_cache.jsonl",
                        help="finished rows are kept here, so a stopped run can resume")
    args = parser.parse_args(argv)
    if args.top < 0 or args.newest < 0:
        parser.error("--top and --newest must be 0 or more")
    if args.max_age_days < 1 or not 1 <= args.workers <= 16:
        parser.error("--max-age-days must be at least 1 and --workers between 1 and 16")
    if args.metadata_only and (args.repos or args.indicators or args.newest):
        parser.error("--metadata-only works with --top and --labels only")
    return args


def write_metadata_table(client, count, out_path, labels, now=lambda: datetime.now(timezone.utc)):
    """Stream metadata rows, most downloaded first, into `out_path`. `count` None means all.

    The table is too large to hold in memory, so rows are appended page by page.
    A state file beside the output remembers the next page; running the same
    command again resumes there.
    """
    state_path = out_path + ".cursor"
    state = _read_state(state_path) if os.path.exists(out_path) else None
    if state is None:
        params = [("sort", "downloads"), ("direction", -1), ("limit", METADATA_PAGE_SIZE)]
        state = {"next_url": api_url("models", params + [("expand[]", f) for f in LIST_FIELDS]), "written": 0}
    with open(out_path, "a" if state["written"] else "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        if not state["written"]:
            writer.writerow(COLUMNS)
        while state["next_url"] and (count is None or state["written"] < count):
            page = client.get_json_url(state["next_url"])
            if isinstance(page, Failure):
                print(f"error: stopped after {state['written']} rows ({page.code}); "
                      f"run the same command again to resume", file=sys.stderr)
                return 1
            models, headers = page
            crawled_at = now()
            for model in models:
                if count is not None and state["written"] >= count:
                    break
                if not (isinstance(model, dict) and isinstance(model.get("id"), str) and REPO_ID.match(model["id"])):
                    continue
                row = metadata_row(model, crawled_at)
                row["is_malicious"] = labels.get(row["repo_id"])
                writer.writerow([_cell(row[column]) for column in COLUMNS])
                state["written"] += 1
            handle.flush()
            state["next_url"] = next_page_url(headers) if models else None
            _write_state(state_path, state)
            print(f"{state['written']} rows", file=sys.stderr)
    if os.path.exists(state_path):
        os.remove(state_path)
    print(f"wrote {state['written']} metadata rows to {out_path}; {client.request_count} requests", file=sys.stderr)
    return 0


def _read_state(path):
    try:
        with open(path, encoding="utf-8") as handle:
            state = json.load(handle)
    except (OSError, ValueError):
        return None
    if isinstance(state, dict) and isinstance(state.get("written"), int) and "next_url" in state:
        return state
    return None


def _write_state(path, state):
    with open(path + ".tmp", "w", encoding="utf-8") as handle:
        json.dump(state, handle)
    os.replace(path + ".tmp", path)


def list_top_repo_ids(client, count):
    page = client.get_json("models", {"sort": "downloads", "direction": -1, "limit": min(count, PAGE_SIZE)})
    repo_ids = []
    while True:
        if isinstance(page, Failure):
            return page
        models, headers = page
        repo_ids.extend(m["id"] for m in models if isinstance(m.get("id"), str) and REPO_ID.match(m["id"]))
        next_url = next_page_url(headers)
        if len(repo_ids) >= count or not models or not next_url:
            return repo_ids[:count]
        page = client.get_json_url(next_url)


def _read_repo_ids(path):
    repo_ids = []
    with open(path, encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            value = line.strip()
            if not value or value.startswith("#"):
                continue
            if not REPO_ID.match(value):
                raise SystemExit(f"error: {path} line {number} is not a repo id")
            repo_ids.append(value)
    return repo_ids


def _read_labels(path):
    labels = {}
    with open(path, encoding="utf-8", newline="") as handle:
        for number, record in enumerate(csv.DictReader(handle), 2):
            repo_id, label = (record.get("repo_id") or "").strip(), (record.get("is_malicious") or "").strip()
            if not REPO_ID.match(repo_id) or label not in ("0", "1"):
                raise SystemExit(f"error: {path} line {number} needs a repo_id and is_malicious of 0 or 1")
            labels[repo_id] = int(label)
    return labels


def _read_indicators(path):
    with open(path, encoding="utf-8") as handle:
        return {line.strip().lower() for line in handle if line.strip() and not line.startswith("#")}


def list_newest_popular_repo_ids(client, count, max_age_days, now, ranking="likes"):
    """The top `count` models created in the last `max_age_days`, ranked by `ranking`.

    Walks the list in ranking order and keeps the recent ones, so brand-new
    repos that nobody uses are skipped. Stops after NEWEST_MAX_PAGES pages.
    """
    params = [("sort", NEWEST_RANKINGS[ranking]), ("direction", -1), ("limit", PAGE_SIZE),
              ("expand[]", "createdAt")]
    url = api_url("models", params)
    repo_ids = []
    for _ in range(NEWEST_MAX_PAGES):
        page = client.get_json_url(url)
        if isinstance(page, Failure):
            return page
        models, headers = page
        repo_ids.extend(m["id"] for m in models
                        if isinstance(m.get("id"), str) and REPO_ID.match(m["id"])
                        and is_recent(m.get("createdAt"), now, max_age_days))
        url = next_page_url(headers)
        if len(repo_ids) >= count or not models or not url:
            break
    return repo_ids[:count]


def _crawl_all(client, repo_ids, cache_path, indicators, workers):
    cached = _read_cache(cache_path)
    publishers = {}
    todo = [repo_id for repo_id in repo_ids if repo_id not in cached]
    done = 0

    def crawl(repo_id):
        return crawl_repo(client, repo_id, datetime.now(timezone.utc), publishers, indicators)

    with open(cache_path, "a", encoding="utf-8") as cache, ThreadPoolExecutor(workers) as pool:
        for row in pool.map(crawl, todo):
            done += 1
            cached[row["repo_id"]] = row
            if row["crawl_status"] != "failed":
                cache.write(json.dumps(row) + "\n")
                cache.flush()
            print(f"[{done}/{len(todo)}] {row['repo_id']}: {row['crawl_status']} {row['crawl_errors'] or ''}",
                  file=sys.stderr)
    return [cached[repo_id] for repo_id in repo_ids]


def _refresh_scanner_flags(client, rows, cache_path, workers):
    """Fill `hf_scanner_flag` for rows crawled before the column was collected.

    One request per row that has no flag. The flag describes the repo's files
    today, which can be newer than the row's `revision_sha`. A failed or
    unfinished lookup leaves the flag empty.
    """
    todo = [row for row in rows if row["hf_scanner_flag"] is None]

    def lookup(row):
        detail = client.get_json(f"models/{row['repo_id']}", {"securityStatus": "true"})
        return None if isinstance(detail, Failure) else scanner_flag(detail[0])

    filled = 0
    with open(cache_path, "a", encoding="utf-8") as cache, ThreadPoolExecutor(workers) as pool:
        for done, (row, flag) in enumerate(zip(todo, pool.map(lookup, todo)), 1):
            if flag is not None:
                row["hf_scanner_flag"] = flag
                cache.write(json.dumps(row) + "\n")
                filled += 1
            if done % 500 == 0 or done == len(todo):
                print(f"scanner flag: {done}/{len(todo)} checked, {filled} filled", file=sys.stderr)


def _read_cache(path):
    rows = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if isinstance(row, dict) and set(row) == set(COLUMNS):
                    rows[row["repo_id"]] = row
    return rows


def _add_name_distances(rows):
    known = [(_short_name(r["repo_id"]), r["publisher_name"], r["downloads_30d"])
             for r in rows if r["downloads_30d"] is not None]
    known = sorted(known, key=lambda item: -item[2])[:NAME_COMPARE_TOP]
    for row in rows:
        if row["downloads_30d"] is not None:
            row["name_edit_distance_to_top_repo"] = nearest_more_popular_name_distance(
                _short_name(row["repo_id"]), row["publisher_name"], row["downloads_30d"], known, TYPOSQUAT_LIMIT)


def _short_name(repo_id):
    return repo_id.rsplit("/", 1)[-1].lower()


def _write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(COLUMNS)
        for row in rows:
            writer.writerow([_cell(row[column]) for column in COLUMNS])


def _cell(value):
    if value is None:
        return ""
    if isinstance(value, bool):
        return int(value)
    return value
