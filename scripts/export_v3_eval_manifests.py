#!/usr/bin/env python3
"""Export public reproducibility manifests for the fixed Paper 1 v3 evaluations."""

from __future__ import annotations

import argparse
import ast
import hashlib
from io import BytesIO
from itertools import combinations
import json
import math
from pathlib import Path
import re

VOCAB_SIZE = 151669
DOMAINS = ("c4_val", "wikitext2_val", "gsm8k_val", "mmlu_val")
GSM_SOURCE_ROWS = 1319
GSM_PANEL_SIZE = 807
OUTCOMES_BYTE_LIMIT = 250_000
SCORER_NAMES = ("extract_gsm8k_answer", "is_gsm8k_correct", "is_gsm_seq_done")
OUTCOME_FIELDS = ("pred_num", "exact", "capped", "gen_tokens", "used_fallback_last_num")
SHA256 = re.compile(r"[0-9a-fA-F]{64}")
LABEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
NUMBER = re.compile(r"[+-]?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?")
# Free text is limited to the exact benchmark prompt and the three scorer functions.
# Reject links, filesystem paths, email addresses and host-qualified references in it.
PRIVATE_REFERENCE = re.compile(
    r"(?i)(?:[a-z][a-z0-9+.-]*://|www\."
    r"|[a-z0-9_.+-]+@[a-z0-9_.-]+"
    r"|(?:^|[\s'\"\x60=(])(?:[a-z]:[\\/]|\\\\|~/|\.\.?/|[a-z_.-][a-z0-9_.-]*/[a-z0-9_.-]+/)"
    r"|(?<![a-z0-9_])/[a-z_.-]"
    r"|(?<![\w.])(?:[a-z0-9-]+\.)+(?:local|lan|corp|internal|localhost|com|net|org|edu|io)(?![\w.])"
    r"|(?<![\w.])(?:[0-9]{1,3}\.){3}[0-9]{1,3}(?![\w.])"
    r"|\b[a-z0-9_.-]+:(?:/|[0-9]{2,5}\b))"
)


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def compact_json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def checked_digest(value, field):
    if not isinstance(value, str) or SHA256.fullmatch(value) is None:
        raise ValueError(f"{field} must be a SHA-256 digest")
    return value


def check_public_text(value, field):
    if PRIVATE_REFERENCE.search(value):
        raise ValueError(f"{field} contains a path, host reference or address")


def item_rows(payload, keys):
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in keys:
            value = payload.get(key)
            if isinstance(value, list):
                return value
            if isinstance(value, dict) and any(field in value for field in keys):
                return item_rows(value, keys)
    raise ValueError("Expected a per-item list in the GSM807 artifact")


def item_id(row):
    if not isinstance(row, dict):
        raise ValueError("Expected an object for each GSM807 item")
    value = row.get("id", row.get("question_id", row.get("item_id")))
    if type(value) is int and 0 <= value < GSM_SOURCE_ROWS:
        return value
    if isinstance(value, str):
        match = re.fullmatch(r"gsm8k:test:(0|[1-9][0-9]{0,3})", value)
        if match and int(match[1]) < GSM_SOURCE_ROWS:
            return value
    raise ValueError("Each item needs a valid GSM8K test ID")


def dataset_index(value):
    return value if type(value) is int else int(value.rsplit(":", 1)[1])


def numeric_answer(value):
    if type(value) is int or type(value) is float and math.isfinite(value):
        return value
    if isinstance(value, str) and NUMBER.fullmatch(value.strip()):
        number = value.strip().replace(",", "")
        number = float(number) if any(char in number for char in ".eE") else int(number)
        if type(number) is int or math.isfinite(number):
            return number
    raise ValueError("Expected a finite numeric GSM807 answer")


def gold_answer(row):
    if "gold_num" in row:
        return numeric_answer(row["gold_num"])
    answer = row.get("answer")
    if isinstance(answer, str):
        _, marker, number = answer.rpartition("####")
        if marker:
            return numeric_answer(number)
    raise ValueError("Panel item needs gold_num or a GSM8K #### answer")


def longest_common_prefix(sequences):
    if not sequences or any(
        not isinstance(seq, list) or not seq or any(type(token) is not int or token < 0 for token in seq)
        for seq in sequences
    ):
        raise ValueError("Every panel item needs a nonempty prompt_ids token list")
    prefix = sequences[0].copy()
    for sequence in sequences[1:]:
        length = min(len(prefix), len(sequence))
        index = 0
        while index < length and prefix[index] == sequence[index]:
            index += 1
        del prefix[index:]
        if not prefix:
            raise ValueError("The panel prompt_ids have no common prefix")
    return prefix


def decode_prefix(tokenizer_path, prefix_ids):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    return tokenizer.decode(prefix_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)


def function_source(path):
    with path.open(encoding="utf-8", newline="") as source_file:
        source = source_file.read()
    tree = ast.parse(source)
    lines = source.splitlines(keepends=True)
    snippets = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in SCORER_NAMES:
            start = node.decorator_list[0].lineno if node.decorator_list else node.lineno
            snippet = "".join(lines[start - 1:node.end_lineno])
            check_public_text(snippet, "Scorer function source")
            snippets[node.name] = snippet
    return snippets


def find_scorer_source(panel_path, explicit_path=None):
    if explicit_path is not None:
        snippets = function_source(explicit_path)
        if snippets.keys() != set(SCORER_NAMES):
            raise ValueError("--scorer-source must define all three requested scorer functions")
        return snippets
    script_dir = Path(__file__).resolve().parent
    roots = (panel_path.parent, panel_path.parent.parent / "scripts", script_dir, script_dir.parent / "src")
    for root in dict.fromkeys(roots):
        for path in sorted(root.glob("*.py")):
            source = path.read_text(encoding="utf-8", errors="replace")
            if all(f"def {name}(" in source for name in SCORER_NAMES):
                snippets = function_source(path)
                if snippets.keys() == set(SCORER_NAMES):
                    return snippets
    return None


def eval_splits_manifest(path):
    import torch

    data = path.read_bytes()
    splits = torch.load(BytesIO(data), map_location="cpu", weights_only=True)
    if not isinstance(splits, dict):
        raise ValueError("Expected evaluation split tensors keyed by domain")
    domains = {}
    for domain in DOMAINS:
        values = splits.get(domain)
        if not isinstance(values, torch.Tensor) or tuple(values.shape) != (16, 2048):
            raise ValueError(f"Expected a (16, 2048) token tensor for {domain}")
        if values.is_floating_point() or values.is_complex() or values.dtype == torch.bool:
            raise ValueError(f"Expected an integer token tensor for {domain}")
        ids = values.to(torch.int64)
        domains[domain] = {
            "shape": list(values.shape),
            "dtype": str(values.dtype),
            "out_of_range_token_count": int(((ids < 0) | (ids >= VOCAB_SIZE)).sum().item()),
        }
    return {
        "sha256": sha256_bytes(data),
        "byte_size": len(data),
        "vocab_size": VOCAB_SIZE,
        "domains": domains,
        "read_eval_windows": {
            "seq_len": 512,
            "source_rows_per_domain": 16,
            "chunks_per_row": 4,
            "selected_windows_per_domain": 32,
            "selected_chunk_stride": 2,
            "windows_per_row": 2,
            "selected_chunk_indices": list(range(0, 64, 2)),
            "selected_source_rows": [window // 2 for window in range(32)],
        },
    }


def panel_manifest(path, tokenizer_path, scorer_path=None):
    raw = path.read_bytes()
    panel = json.loads(raw)
    metadata = panel if isinstance(panel, dict) else {}
    headers = metadata.get("metadata", {})
    hashes = headers if isinstance(headers, dict) else {}
    items = item_rows(panel, ("GSM807", "items", "data"))
    if len(items) != GSM_PANEL_SIZE:
        raise ValueError(f"Expected {GSM_PANEL_SIZE} panel items, found {len(items)}")
    records = []
    for item in items:
        identifier = item_id(item)
        question = item.get("question")
        digest = (sha256_bytes(question.encode("utf-8")) if isinstance(question, str)
                  else checked_digest(item.get("question_sha256"), "question_sha256"))
        records.append({"id": identifier, "gold_num": gold_answer(item), "question_sha256": digest})
    ids = [record["id"] for record in records]
    if len({dataset_index(value) for value in ids}) != len(ids):
        raise ValueError("Duplicate item ID in the panel")

    prefix_ids = longest_common_prefix([item.get("prompt_ids") for item in items])
    prefix = decode_prefix(tokenizer_path, prefix_ids)
    check_public_text(prefix, "Decoded prompt prefix")
    decoded_sha = sha256_bytes(prefix.encode("utf-8"))
    token_ids_sha = sha256_bytes(compact_json(prefix_ids).encode("utf-8"))
    ordered_ids_sha = sha256_bytes(compact_json(ids).encode("utf-8"))
    manifest = {
        "dataset": {"name": "openai/gsm8k", "config": "main", "split": "test",
                    "source_rows": GSM_SOURCE_ROWS, "excluded_rows": GSM_SOURCE_ROWS - GSM_PANEL_SIZE,
                    "evaluated_rows": GSM_PANEL_SIZE},
        "panel_sha256": sha256_bytes(raw),
        "ids_sha256": checked_digest(metadata.get("ids_sha256", hashes.get("ids_sha256", ordered_ids_sha)),
                                     "ids_sha256"),
        "ordered_ids_json_sha256": ordered_ids_sha,
        "prompt_prefix_sha256": checked_digest(metadata.get("prompt_prefix_sha256",
                                                            hashes.get("prompt_prefix_sha256", decoded_sha)),
                                               "prompt_prefix_sha256"),
        "decoded_prompt_prefix_sha256": decoded_sha,
        "prompt_prefix_ids_json_sha256": token_ids_sha,
        "prompt_prefix_ids": prefix_ids,
        "prompt_prefix": prefix,
        "items": records,
    }
    snippets = find_scorer_source(path, scorer_path)
    if snippets is not None:
        manifest["scorer_source"] = snippets
    return manifest


def required_field(row, key, *aliases):
    for name in (key, *aliases):
        if name in row:
            return row[name]
    raise ValueError(f"Result item is missing {key}")


def boolean_field(row, key, *aliases):
    value = required_field(row, key, *aliases)
    if type(value) is bool or type(value) is int and value in (0, 1):
        return bool(value)
    raise ValueError(f"Result item {key} must be a boolean or 0/1")


def compact_result_item(row):
    pred = required_field(row, "pred_num", "prediction_num")
    gen_tokens = required_field(row, "gen_tokens", "generated_tokens", "generation_tokens")
    if type(gen_tokens) is not int or gen_tokens < 0:
        raise ValueError("Result item gen_tokens must be a nonnegative integer")
    return {
        "pred_num": numeric_answer(pred) if pred is not None else None,
        "exact": boolean_field(row, "exact", "correct"),
        "capped": boolean_field(row, "capped", "hit_cap"),
        "gen_tokens": gen_tokens,
        "used_fallback_last_num": boolean_field(row, "used_fallback_last_num", "fallback_last_num"),
    }


def load_result(path, panel_records):
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = item_rows(payload, ("items", "per_item", "per_example", "outcomes",
                               "results", "GSM807", "records", "predictions", "rows"))
    by_id = {}
    for row in rows:
        key = dataset_index(item_id(row))
        if key in by_id:
            raise ValueError("Duplicate item ID in a result")
        by_id[key] = row
    indices = [dataset_index(record["id"]) for record in panel_records]
    if by_id.keys() != set(indices):
        raise ValueError("Result item IDs do not match the panel")
    aligned = []
    for key, record in zip(indices, panel_records):
        row = by_id[key]
        if "gold_num" in row and numeric_answer(row["gold_num"]) != record["gold_num"]:
            raise ValueError("Result gold_num does not match the panel")
        aligned.append(compact_result_item(row))
    return {field: [item[field] for item in aligned] for field in OUTCOME_FIELDS}


def mcnemar_p_exact(b, c):
    n = b + c
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(b, c) + 1)) / (1 << n))


def mcnemar_table(a, b):
    both_right = sum(x and y for x, y in zip(a, b))
    a_only = sum(a) - both_right
    b_only = sum(b) - both_right
    return {"both_right": both_right, "a_only": a_only, "b_only": b_only,
            "both_wrong": len(a) - both_right - a_only - b_only, "p_exact": mcnemar_p_exact(a_only, b_only)}


def outcomes_manifest(panel, result_paths):
    records = panel["items"]
    models = {}
    summary = {}
    for label, path in result_paths.items():
        values = load_result(path, records)
        models[label] = values
        exact_sum, capped_count = sum(values["exact"]), sum(values["capped"])
        summary[label] = {"exact_sum": exact_sum, "accuracy": exact_sum / len(records),
                          "capped_count": capped_count, "capped_frac": capped_count / len(records)}
    return {
        "items": [{"id": item["id"], "gold_num": item["gold_num"]} for item in records],
        # Each model field is stored as a column in the same order as items.
        "models": models,
        "summary": summary,
        "pairwise_mcnemar": {f"{a}:{b}": mcnemar_table(models[a]["exact"], models[b]["exact"])
                             for a, b in combinations(models, 2)},
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-splits", type=Path, required=True)
    parser.add_argument("--gsm807-panel", type=Path, required=True)
    parser.add_argument("--gsm807-result", action="append", default=[], metavar="LABEL=PATH")
    parser.add_argument("--scorer-source", type=Path)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    args.results = {}
    for entry in args.gsm807_result:
        label, sep, path = entry.partition("=")
        if not sep or not path or LABEL.fullmatch(label) is None or label in args.results:
            parser.error("--gsm807-result requires unique public LABEL=PATH entries")
        check_public_text(label, "Model label")
        args.results[label] = Path(path)
    return args


def main(argv=None):
    args = parse_args(argv)
    splits = eval_splits_manifest(args.eval_splits)
    panel = panel_manifest(args.gsm807_panel, args.tokenizer, args.scorer_source)
    outcomes = outcomes_manifest(panel, args.results)
    files = {
        "eval_splits_manifest.json": compact_json(splits) + "\n",
        "gsm807_panel_manifest.json": compact_json(panel) + "\n",
        "gsm807_item_outcomes.json": compact_json(outcomes) + "\n",
    }
    if len(files["gsm807_item_outcomes.json"].encode("utf-8")) >= OUTCOMES_BYTE_LIMIT:
        raise ValueError("GSM807 outcomes exceed the 250 KB public manifest limit")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for filename, contents in files.items():
        (args.out_dir / filename).write_text(contents, encoding="utf-8")


if __name__ == "__main__":
    main()
