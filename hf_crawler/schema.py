"""The output contract: the CSV columns, in order.

Add new columns at the end. Do not rename or reorder existing ones: the trained
model depends on these names.
"""

SCHEMA_VERSION = "3"

FORMATS = ("safetensors", "gguf", "onnx", "pickle", "keras", "archive", "script")

OPCODES = ("GLOBAL", "STACK_GLOBAL", "REDUCE", "INST", "OBJ", "BUILD")

IDENTIFIER_COLUMNS = ["repo_id", "revision_sha", "publisher_name"]

CRAWL_COLUMNS = ["schema_version", "crawled_at", "crawl_status", "crawl_errors"]

REPO_COLUMNS = [
    "repo_age_days", "days_since_last_commit", "commit_count",
    "downloads_30d", "likes", "spaces_using_count",
    "gated", "library_name", "pipeline_tag", "license",
    "has_model_card", "model_card_chars", "declares_base_model",
    "file_count", "total_bytes", "parameter_count",
]

PUBLISHER_COLUMNS = [
    "publisher_type", "publisher_verified", "publisher_account_age_days",
    "publisher_model_count", "publisher_follower_count",
    "publisher_prior_removed_repos", "name_edit_distance_to_top_repo",
]

FORMAT_COLUMNS = (
    [f"{fmt}_file_count" for fmt in FORMATS]
    + [f"{fmt}_bytes" for fmt in FORMATS]
    + ["safetensors_only", "pickle_without_safetensors_twin",
       "extension_magic_mismatch_count", "model_files_magic_checked"]
)

PICKLE_COLUMNS = (
    ["pickle_files_read", "pickle_bytes_not_read"]
    + [f"opcode_{name.lower()}_count" for name in OPCODES]
    + ["pickle_imports", "imports_outside_allowlist_count",
       "dangerous_import_count", "broken_stream_count", "nested_pickle_count"]
)

CODE_COLUMNS = [
    "requires_remote_code", "python_file_count", "shell_file_count",
    "keras_files_read", "keras_lambda_layer_present",
    "chat_template_chars", "chat_template_suspicious_construct_count",
    "network_indicator_matches",
]

TEXT_COLUMNS = ["model_card_text"]

LABEL_COLUMNS = ["hf_scanner_flag", "is_malicious"]

# Added in schema version 2. From this version the pickle columns also count
# the pickles found inside NumPy files.
NUMPY_COLUMNS = ["numpy_file_count", "numpy_files_read", "numpy_pickle_count", "numpy_malformed_count"]

GGUF_COLUMNS = ["gguf_files_read", "gguf_header_anomaly_count"]

# Added in schema version 3. From this version `keras_lambda_layer_present` is also
# true for a Lambda layer in the `keras_metadata.pb` of a TensorFlow SavedModel.
TF_GRAPH_COLUMNS = ["tf_graph_file_count", "tf_graph_files_read",
                    "tf_graph_file_op_count", "tf_graph_network_op_count"]

COLUMNS = (
    IDENTIFIER_COLUMNS + CRAWL_COLUMNS + REPO_COLUMNS + PUBLISHER_COLUMNS
    + FORMAT_COLUMNS + PICKLE_COLUMNS + CODE_COLUMNS + TEXT_COLUMNS + LABEL_COLUMNS
    + NUMPY_COLUMNS + GGUF_COLUMNS + TF_GRAPH_COLUMNS
)

# Columns this crawler cannot fill. They stay empty, which means "not collected".
NOT_COLLECTED = (
    "publisher_prior_removed_repos",
)
