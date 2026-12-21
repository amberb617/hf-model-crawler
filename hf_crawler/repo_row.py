"""Service: crawl one repo and build its table row.

A value the crawl could not get stays None (an empty CSV cell). It is never
written as 0, so "not checked" and "checked and clean" stay different.
"""

from datetime import datetime

from .file_facts import SHELL_EXTENSIONS, Limits, RepoFile, inspect_files, \
    is_tf_graph_file, pickle_without_safetensors_twin, summarize_formats
from .http_client import Failure
from .pickle_facts import is_allowed_import, is_dangerous_import, is_nested_loader
from .schema import COLUMNS, FORMATS, OPCODES, SCHEMA_VERSION
from .text_facts import clean_card_text, count_indicator_matches, \
    count_suspicious_template_constructs

CARD_FETCH_BYTES = 64 * 1024
CARD_TEXT_CHARS = 4000


# Fields the list endpoint is asked for, so one request describes many repos.
LIST_FIELDS = (
    "siblings", "createdAt", "lastModified", "sha", "downloads", "likes", "gated", "author",
    "config", "safetensors", "gguf", "cardData", "tags", "library_name", "pipeline_tag", "disabled",
)


def metadata_row(detail, now):
    """Row built only from the API description of a repo. No file is read.

    Works for one entry of the list endpoint and for the per-repo detail call.
    Everything that needs file content stays None.
    """
    repo_id = detail.get("id") or detail.get("modelId")
    row = _empty_row(repo_id, now)
    files = _files(detail)
    config = detail.get("config") or {}
    template = _chat_template(detail, config)
    row.update(revision_sha=detail.get("sha"), publisher_name=_publisher(detail, repo_id))
    row.update(_repo_facts(detail, _card_data(detail), files, now))
    row.update(_format_facts(files, _sizes_known(detail)))
    row["requires_remote_code"] = bool(config.get("auto_map")) or "custom_code" in (detail.get("tags") or [])
    row["chat_template_chars"] = len(template)
    row["chat_template_suspicious_construct_count"] = count_suspicious_template_constructs(template)
    row.update(crawl_status="metadata", crawl_errors="")
    return row


# Worst first. A level the Hub adds later sorts after these and is kept by name.
SCANNER_LEVELS = ("unsafe", "suspicious", "caution")
DETAIL_PARAMS = {"blobs": "true", "securityStatus": "true"}


def scanner_flag(detail):
    """Worst level the Hub's own scanners report for the repo's current files.

    None when the Hub has not finished scanning or did not answer: an unfinished
    scan is not a clean one. "none" only when scans are done and list no issue.
    """
    status = detail.get("securityRepoStatus")
    if not isinstance(status, dict) or status.get("scansDone") is not True:
        return None
    issues = status.get("filesWithIssues")
    if not isinstance(issues, list):
        return None
    levels = {str(issue.get("level")) for issue in issues if isinstance(issue, dict) and issue.get("level")}
    if not levels:
        return "none"
    for level in SCANNER_LEVELS:
        if level in levels:
            return level
    return sorted(levels)[0]


def crawl_repo(client, repo_id, now, publishers, indicators=None, limits=Limits()):
    """Return one row (dict keyed by schema column) for `repo_id`, with file content read.

    `publishers` is a dict used as a cache of publisher lookups across repos.
    """
    errors = []
    detail = client.get_json(f"models/{repo_id}", DETAIL_PARAMS)
    if isinstance(detail, Failure):
        row = _empty_row(repo_id, now)
        row.update(crawl_status="failed", crawl_errors=f"detail:{detail.code}")
        return row
    detail = detail[0]
    row = metadata_row(detail, now)
    row["repo_id"] = repo_id
    row["hf_scanner_flag"] = scanner_flag(detail)
    revision = row["revision_sha"]
    files = _files(detail)
    template = _chat_template(detail, detail.get("config") or {})

    row["commit_count"] = _commit_count(client, repo_id, revision, errors)
    row.update(_publisher_facts(client, row["publisher_name"], publishers, now, errors))

    card_text = _card_text(client, repo_id, revision, files, errors)
    if card_text is not None:
        row["model_card_chars"] = len(card_text)
        row["model_card_text"] = clean_card_text(card_text, CARD_TEXT_CHARS)
    if indicators is not None and card_text is not None:
        row["network_indicator_matches"] = count_indicator_matches(card_text + " " + template, indicators)

    file_facts = inspect_files(client, repo_id, revision, files, limits)
    errors.extend(file_facts.errors)
    row.update(_inspection_facts(file_facts, row))

    row["crawl_status"] = "partial" if errors else "ok"
    row["crawl_errors"] = ";".join(sorted(set(errors)))
    return row


def _empty_row(repo_id, now):
    row = dict.fromkeys(COLUMNS)
    row.update(repo_id=repo_id, schema_version=SCHEMA_VERSION, crawled_at=now.isoformat())
    return row


def _files(detail):
    return [RepoFile(s.get("rfilename", ""), s.get("size") or 0) for s in detail.get("siblings") or []]


def _sizes_known(detail):
    """The list endpoint names files without sizes; the detail call with blobs has them."""
    siblings = detail.get("siblings") or []
    return bool(siblings) and all("size" in s for s in siblings)


def _publisher(detail, repo_id):
    return detail.get("author") or (repo_id or "").split("/")[0]


def _card_data(detail):
    card = detail.get("cardData")
    return card if isinstance(card, dict) else {}


def _repo_facts(detail, card, files, now):
    tags = detail.get("tags") or []
    license_tag = next((t.split(":", 1)[1] for t in tags if t.startswith("license:")), None)
    parameters = (detail.get("safetensors") or {}).get("total") or (detail.get("gguf") or {}).get("total")
    license_name = card.get("license") or license_tag
    return {
        "repo_age_days": _days_since(detail.get("createdAt"), now),
        "days_since_last_commit": _days_since(detail.get("lastModified"), now),
        "downloads_30d": detail.get("downloads"),
        "likes": detail.get("likes"),
        "spaces_using_count": len(detail["spaces"]) if isinstance(detail.get("spaces"), list) else None,
        "gated": detail.get("gated") not in (False, None),
        "library_name": detail.get("library_name"),
        "pipeline_tag": detail.get("pipeline_tag"),
        "license": license_name if isinstance(license_name, str) else None,
        "has_model_card": any(f.path == "README.md" for f in files),
        "declares_base_model": bool(card.get("base_model")),
        "file_count": len(files),
        "total_bytes": sum(f.size for f in files) if _sizes_known(detail) else None,
        "parameter_count": parameters,
    }


def _days_since(timestamp, now):
    if not timestamp:
        return None
    try:
        then = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
    except ValueError:
        return None
    return max(0, (now - then).days)


def _commit_count(client, repo_id, revision, errors):
    result = client.get_json(f"models/{repo_id}/commits/{revision}", {"limit": 1})
    if isinstance(result, Failure):
        errors.append(f"commits:{result.code}")
        return None
    total = result[1].get("x-total-count")
    return int(total) if total and total.isdigit() else None


def _publisher_facts(client, name, cache, now, errors):
    if name not in cache:
        cache[name] = _lookup_publisher(client, name)
    found = cache[name]
    if isinstance(found, Failure):
        errors.append(f"publisher:{found.code}")
        return {}
    kind, data = found
    return {
        "publisher_type": kind,
        "publisher_verified": data.get("isVerified") if kind == "organization" else None,
        "publisher_account_age_days": _days_since(data.get("createdAt"), now),
        "publisher_model_count": data.get("numModels"),
        "publisher_follower_count": data.get("numFollowers"),
    }


def _lookup_publisher(client, name):
    user = client.get_json(f"users/{name}/overview")
    if not isinstance(user, Failure):
        return "user", user[0]
    if user.code != "http_404":
        return user
    organization = client.get_json(f"organizations/{name}/overview")
    if isinstance(organization, Failure):
        return organization
    return "organization", organization[0]


def _format_facts(files, sizes_known):
    counts, sizes = summarize_formats(files)
    facts = {f"{fmt}_file_count": counts[fmt] for fmt in FORMATS}
    facts.update({f"{fmt}_bytes": sizes[fmt] if sizes_known else None for fmt in FORMATS})
    weights = sum(counts[fmt] for fmt in ("safetensors", "gguf", "onnx", "pickle", "keras"))
    facts["safetensors_only"] = counts["safetensors"] > 0 and weights == counts["safetensors"]
    facts["pickle_without_safetensors_twin"] = pickle_without_safetensors_twin(files)
    facts["numpy_file_count"] = sum(1 for f in files if f.format == "numpy")
    facts["tf_graph_file_count"] = sum(1 for f in files if is_tf_graph_file(f))
    facts["python_file_count"] = sum(1 for f in files if f.extension == ".py")
    facts["shell_file_count"] = sum(1 for f in files if f.extension in SHELL_EXTENSIONS)
    return facts


def _card_text(client, repo_id, revision, files, errors):
    card = next((f for f in files if f.path == "README.md"), None)
    if card is None or card.size == 0:
        return ""
    raw = client.get_file_range(repo_id, revision, card.path, 0, min(card.size, CARD_FETCH_BYTES) - 1)
    if isinstance(raw, Failure):
        errors.append(f"card:{raw.code}")
        return None
    return raw.decode("utf-8", "replace")


def _chat_template(detail, config):
    candidates = [
        (config.get("tokenizer_config") or {}).get("chat_template"),
        config.get("chat_template_jinja"),
        (detail.get("gguf") or {}).get("chat_template"),
    ]
    parts = []
    for candidate in candidates:
        if isinstance(candidate, str):
            parts.append(candidate)
        elif isinstance(candidate, list):
            parts.extend(str(item.get("template", "")) for item in candidate if isinstance(item, dict))
    return "\n".join(parts)


def _inspection_facts(facts, counts):
    """`counts` holds the per-format file counts taken from the file listing."""
    pickle_file_count, keras_file_count = counts["pickle_file_count"], counts["keras_file_count"]
    numpy_file_count, gguf_file_count = counts["numpy_file_count"], counts["gguf_file_count"]
    imports = sorted(facts.pickle.imports)
    row = {
        "model_files_magic_checked": facts.magic_checked,
        "extension_magic_mismatch_count": facts.magic_mismatches,
        "pickle_files_read": facts.pickle_files_read,
        "pickle_bytes_not_read": facts.pickle_bytes_not_read,
        "keras_files_read": facts.keras_files_read,
        "keras_lambda_layer_present": _keras_lambda(facts, keras_file_count),
        "numpy_files_read": facts.numpy_files_read,
        "gguf_files_read": facts.gguf_files_read,
        "tf_graph_files_read": facts.tf_graph_files_read,
    }
    # A count stays empty, not zero, when files of that kind exist and none was read.
    if not gguf_file_count or facts.gguf_files_read:
        row["gguf_header_anomaly_count"] = facts.gguf_anomalies
    if not counts["tf_graph_file_count"] or facts.tf_graph_files_read:
        row["tf_graph_file_op_count"] = facts.tf_graph_file_ops
        row["tf_graph_network_op_count"] = facts.tf_graph_network_ops
    if not numpy_file_count or facts.numpy_files_read:
        row["numpy_pickle_count"] = facts.numpy_pickle_count
        row["numpy_malformed_count"] = facts.numpy_malformed_count
    holders_read = facts.pickle_files_read + facts.numpy_files_read
    if (pickle_file_count or numpy_file_count) and not holders_read:
        return row  # nothing was read, so the pickle facts stay empty, not zero
    row.update({f"opcode_{name.lower()}_count": facts.pickle.opcode_counts[name] for name in OPCODES})
    row.update({
        "pickle_imports": " ".join(imports),
        "imports_outside_allowlist_count": sum(1 for name in imports if not is_allowed_import(name)),
        "dangerous_import_count": sum(1 for name in imports if is_dangerous_import(name)),
        "broken_stream_count": facts.pickle.broken_streams,
        "nested_pickle_count": sum(1 for name in imports if is_nested_loader(name)),
    })
    return row


def _keras_lambda(facts, keras_file_count):
    if facts.keras_lambda_found:
        return True
    if keras_file_count == 0 or facts.keras_files_read == keras_file_count:
        return False
    return None  # some Keras files were not read
