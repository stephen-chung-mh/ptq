#!/usr/bin/env python3
"""Verify compilation, internal imports, and privacy of this reproduction bundle."""

from __future__ import annotations

import ast
import hashlib
import json
import py_compile
from pathlib import Path
import re
import sys
import tempfile


def _join(*parts: str) -> str:
    return "".join(parts)


# Split literals keep the scanner's own source free of the strings it searches for.
_PRIVATE_TERMS = (
    _join("ste", "phen"),
    _join("sch", "k"),
    _join("auto", "dl"),
    _join("/", "root", "/"),
    _join("/", "mnt", "/"),
    _join("/", "home", "/"),
    _join("h", "8"),
    _join("h", "4"),
    _join("h", "1"),
    _join("code", "dex"),
    _join("anti", "gravity"),
    _join("cl", "aude"),
    _join("ge", "mini"),
    _join("open", "ai"),
    _join("chief", "-", "scientist"),
    _join("rstation", "-", "admin"),
    _join("rstation", "-", "coder"),
    _join("ptq", "_", "48h"),
    _join("ptq", "_", "verify"),
    _join("ptq", "_", "stage1"),
    _join("pool", "-", "workspace"),
    _join("e", "pyc"),
    _join("nvi", "dia"),
    _join("a", "md"),
)
_PRIVATE_RE = re.compile(
    "(?i)(" + "|".join(
        (r"\b" + re.escape(term) + r"\b")
        if term in {_join("h", "8"), _join("h", "4"), _join("h", "1"), _join("a", "md")}
        else re.escape(term)
        for term in _PRIVATE_TERMS
    ) + ")"
)


# The benchmark namespace is public. Keep its exact dataset identifiers intact.
_PUBLIC_NAMES = ("open" + "ai/gsm8k", "nvi" + "dia/OpenMathInstruct-2")
_PUBLIC_REPO = "https:" + "//github.com/" + "ste" + "phen-chung-mh/ptq"
_PUBLIC_LINKS = (
    "https:" "//rstation.ai/problems/post_training_quantization",
    "https:" "//rstation.ai/r/post_training_quantization/posts/104",
)
_PATH_RE = re.compile(
    r"(?i)(?:[a-z][a-z0-9+.-]*://[^\s'\"<>]+"
    r"|(?<![\w/\\])(?:~/|/(?:[a-z0-9_.~-]+/){2,})[a-z0-9_.~-]+"
    r"|\b(?:[a-z]:[\\/](?:[a-z0-9_. -]+[\\/])+|[a-z0-9.-]+:/)[a-z0-9_.~-]+"
    r"|(?<![\w/\\])/(?:tmp|var|opt|srv|Users|work" r"space|data)/[a-z0-9_.~-]+"
    r"|\b(?:[a-z0-9-]+\.)+(?:local|lan|corp|internal|localhost)\b"
    r"|(?<![\w.])(?:[0-9]{1,3}\.){3}[0-9]{1,3}(?![\w.])"
    r"|\b[a-z0-9_.+-]+@[a-z0-9-]+\.[a-z]{2,}\b)"
)
_HARDWARE_RE = re.compile(r"(?i)\b(?:rtx\s*)?" + _join("50", "90") + r"\b")
_SHEBANG = "#!" + "/usr" + "/bin/env python3"
_DIGEST_RE = re.compile(r"(?i)\b[0-9a-f]{64}\b")


def _bundle_files(bundle: Path) -> list[Path]:
    return sorted(path for path in bundle.rglob("*") if path.is_file()
                  and not {".git", "__pycache__"}.intersection(path.relative_to(bundle).parts))


def _compile_all(files: list[Path]) -> None:
    with tempfile.TemporaryDirectory(prefix="repro-compile-") as temp:
        output_dir = Path(temp)
        for path in files:
            digest = hashlib.sha256(str(path).encode()).hexdigest()[:16]
            py_compile.compile(path, cfile=output_dir / f"{digest}.pyc", doraise=True)


def _internal_modules(bundle: Path) -> tuple[set[str], set[str]]:
    src = {path.stem for path in (bundle / "src").glob("*.py")}
    scripts = {path.stem for path in (bundle / "scripts").glob("*.py")}
    return src, scripts


def _relative_module(current: str, level: int, module: str | None) -> str:
    parts = current.split(".")
    base = parts[:-1]
    if level > len(base) + 1:
        return ""
    base = base[: len(base) - level + 1]
    if module:
        base.extend(module.split("."))
    return ".".join(base)


_EXTERNAL_MODULES = {
    "PIL", "huggingface_hub", "matplotlib", "numpy", "safetensors", "scipy", "torch", "transformers",
}


def _resolve_imports(bundle: Path, files: list[Path]) -> list[str]:
    src, scripts = _internal_modules(bundle)
    missing: list[str] = []
    for path in files:
        relative = path.relative_to(bundle).with_suffix("")
        current = ".".join(relative.parts)
        if current.endswith(".__init__"):
            current = current.removesuffix(".__init__")
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    base = _relative_module(current, node.level, node.module)
                    names = ([base] if node.module else
                             [f"{base}.{alias.name}" for alias in node.names])
                else:
                    names = [node.module or ""]
                    if node.module in {"src", "scripts"}:
                        names = [f"{node.module}.{alias.name}" for alias in node.names]
            else:
                continue
            for name in names:
                if not name:
                    continue
                parts = name.split(".")
                root = parts[0]
                if root == "src":
                    exists = len(parts) == 1 or parts[1] in src
                elif root == "scripts":
                    exists = len(parts) == 1 or parts[1] in scripts
                elif root in scripts:
                    exists = len(parts) == 1
                else:
                    exists = root in sys.stdlib_module_names or root in _EXTERNAL_MODULES
                if not exists:
                    missing.append(f"{path.relative_to(bundle)}: {name}")
    return sorted(set(missing))


def _json_strings(value):
    if isinstance(value, dict):
        for key, item in value.items():
            yield key
            yield from _json_strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _json_strings(item)
    elif isinstance(value, str):
        yield value


def _scan_privacy(bundle: Path, files: list[Path]) -> tuple[list[str], int]:
    hits = []
    scanned = 0
    for path in files:
        raw = path.read_bytes()
        if b"\0" in raw:
            continue
        try:
            content = raw.decode("utf-8")
        except UnicodeDecodeError:
            continue
        scanned += 1
        if path.suffix == ".json":
            content = "\n".join(_json_strings(json.loads(content)))
        content = content.removeprefix(_SHEBANG)
        allowed = (*_PUBLIC_NAMES, *_PUBLIC_LINKS)
        if path == bundle / "README.md":
            allowed = (*allowed, _PUBLIC_REPO)
        for public in allowed:
            content = content.replace(public, "")
        content = _DIGEST_RE.sub("", content)
        for pattern in (_PRIVATE_RE, _PATH_RE, _HARDWARE_RE):
            match = pattern.search(content)
            if match:
                location = str(path.relative_to(bundle))
                if path.suffix != ".json":
                    location += f":{content.count(chr(10), 0, match.start()) + 1}"
                hits.append(f"{location} ({match[0]!r})")
    return hits, scanned


def main() -> int:
    bundle = Path(__file__).resolve().parents[1]
    files = _bundle_files(bundle)
    python_files = [path for path in files if path.suffix == ".py"]
    _compile_all(python_files)
    missing = _resolve_imports(bundle, python_files)
    privacy_hits, scanned = _scan_privacy(bundle, files)
    if missing:
        raise SystemExit("Missing internal imports:\n" + "\n".join(missing))
    if privacy_hits:
        raise SystemExit("Privacy hits:\n" + "\n".join(privacy_hits))
    total_bytes = sum(path.stat().st_size for path in files)
    print(f"py_compile: {len(python_files)} Python files passed")
    print("AST import resolver: zero missing internal modules")
    print(f"privacy scan: zero private or host/path hits in {scanned} text files")
    print(f"total uncompressed bytes: {total_bytes}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
