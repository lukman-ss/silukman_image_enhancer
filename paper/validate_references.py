"""
validate_references.py
Validate paper/references.bib against paper/preprint.md.

Checks:
  1. Every citation key used in preprint.md exists in references.bib
  2. Every key defined in references.bib is used in preprint.md
  3. No placeholder text remains in preprint.md or references.bib
  4. DOIs follow the format 10.XXXX/... or 10.XXXXX/...
  5. URLs for official documentation point to recognised official domains

Run from the project root:
    python paper/validate_references.py
"""

import re
import sys
from pathlib import Path

# ── Paths ────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
PREPRINT = ROOT / "paper" / "preprint.md"
BIB = ROOT / "paper" / "references.bib"

# ── Trusted domains for official documentation URLs ───────────────────────────
OFFICIAL_DOMAINS = {
    "onnxruntime.ai",
    "learn.microsoft.com",
    "microsoft.com",
    "github.com",
    "arxiv.org",
    "doi.org",
    "zenodo.org",
    "ieee.org",
    "ieeexplore.ieee.org",
}

# ── Placeholder patterns that must NOT appear ─────────────────────────────────
PLACEHOLDER_PATTERNS = [
    r"Placeholder Ref",
    r"Placeholder\s+Ref",
    r"\[Placeholder\]",
    r"Academic Literature Placeholder",
    r"Microsoft Documentation Placeholder",
]

ERRORS = []
WARNINGS = []


def fail(msg: str):
    ERRORS.append(f"  [FAIL] {msg}")


def warn(msg: str):
    WARNINGS.append(f"  [WARN] {msg}")


# ── 1. Parse BibTeX keys ──────────────────────────────────────────────────────
def parse_bib_keys(bib_path: Path) -> dict[str, str]:
    """Return {key: entry_type} for every @type{key, ... } block found."""
    text = bib_path.read_text(encoding="utf-8")
    pattern = re.compile(r"@(\w+)\s*\{\s*([a-zA-Z0-9_:.-]+)\s*,", re.MULTILINE)
    return {m.group(2): m.group(1) for m in pattern.finditer(text)}


# ── 2. Parse DOIs from BibTeX ─────────────────────────────────────────────────
def parse_bib_dois(bib_path: Path) -> list[tuple[str, str]]:
    """Return [(key, doi_value)] for every doi = {...} field found."""
    text = bib_path.read_text(encoding="utf-8")
    # Find key context (simple: group by entry)
    entries = re.split(r"(?=@\w+\s*\{)", text)
    results = []
    for entry in entries:
        key_m = re.search(r"@\w+\s*\{\s*([a-zA-Z0-9_:.-]+)\s*,", entry)
        doi_m = re.search(r"\bdoi\s*=\s*[{\"](.*?)[}\"]", entry, re.IGNORECASE)
        if key_m and doi_m:
            results.append((key_m.group(1), doi_m.group(1).strip()))
    return results


# ── 3. Parse URLs from BibTeX ─────────────────────────────────────────────────
def parse_bib_urls(bib_path: Path) -> list[tuple[str, str]]:
    """Return [(key, url_value)] for every url = {...} field found."""
    text = bib_path.read_text(encoding="utf-8")
    entries = re.split(r"(?=@\w+\s*\{)", text)
    results = []
    for entry in entries:
        key_m = re.search(r"@\w+\s*\{\s*([a-zA-Z0-9_:.-]+)\s*,", entry)
        url_m = re.search(r"\burl\s*=\s*[{\"](.*?)[}\"]", entry, re.IGNORECASE | re.DOTALL)
        if key_m and url_m:
            url = url_m.group(1).strip().replace("\n", "").replace(" ", "")
            results.append((key_m.group(1), url))
    return results


# ── 4. Parse citation keys used in preprint.md ───────────────────────────────
def parse_used_keys(preprint_path: Path) -> set[str]:
    """Return the set of citation keys referenced via [@key] or [@key1; @key2] in text.
    Excludes occurrences inside backtick code spans (inline code).
    """
    text = preprint_path.read_text(encoding="utf-8")
    # Remove all inline code spans (`...`) to avoid matching @key inside them
    text_no_code = re.sub(r"`[^`]+`", "", text)
    # Match Pandoc-style [@key] citations; handle multi-key [@k1; @k2]
    keys = set()
    for m in re.finditer(r"@([a-zA-Z0-9_:.-]+)", text_no_code):
        key = m.group(1).rstrip(".,;:}")  # strip trailing punctuation but not ]
        if key:
            keys.add(key)
    return keys


# ── 5. Validate DOI format ────────────────────────────────────────────────────
DOI_PATTERN = re.compile(r"^10\.\d{4,9}/.+$")

def validate_doi(doi: str) -> bool:
    """Return True if the DOI matches the standard format 10.XXXX/..."""
    return bool(DOI_PATTERN.match(doi))


# ── 6. Validate URL domain ────────────────────────────────────────────────────
def extract_domain(url: str) -> str | None:
    m = re.match(r"https?://([^/]+)", url)
    return m.group(1).lower() if m else None


def validate_url_domain(url: str) -> bool:
    domain = extract_domain(url)
    if domain is None:
        return False
    for trusted in OFFICIAL_DOMAINS:
        if domain == trusted or domain.endswith("." + trusted):
            return True
    return False


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("Reference Validation Report")
    print("=" * 60)

    # File existence
    for p, label in [(PREPRINT, "preprint.md"), (BIB, "references.bib")]:
        if not p.exists():
            fail(f"{label} not found at {p}")
    if ERRORS:
        for e in ERRORS:
            print(e)
        sys.exit(1)

    bib_text = BIB.read_text(encoding="utf-8")
    preprint_text = PREPRINT.read_text(encoding="utf-8")

    bib_keys = parse_bib_keys(BIB)
    used_keys = parse_used_keys(PREPRINT)

    print(f"\n[1] BibTeX keys defined  : {len(bib_keys)}")
    print(f"[2] Citation keys used   : {len(used_keys)}")

    # ── Check: used keys present in bib ─────────────────────────────────────
    missing_in_bib = used_keys - set(bib_keys.keys())
    if missing_in_bib:
        for k in sorted(missing_in_bib):
            fail(f"Key '@{k}' used in preprint.md but NOT defined in references.bib")
    else:
        print("\n[OK] All citation keys used in preprint.md are defined in references.bib.")

    # ── Check: defined keys all used ────────────────────────────────────────
    unused_in_preprint = set(bib_keys.keys()) - used_keys
    if unused_in_preprint:
        for k in sorted(unused_in_preprint):
            warn(f"Key '@{k}' is defined in references.bib but NOT cited in preprint.md")
    else:
        print("[OK] All BibTeX keys are cited at least once.")

    # ── Check: no placeholder text ──────────────────────────────────────────
    print("\n[3] Checking for placeholder text ...")
    placeholder_found = False
    for pattern in PLACEHOLDER_PATTERNS:
        for source_label, source_text in [("preprint.md", preprint_text), ("references.bib", bib_text)]:
            matches = re.findall(pattern, source_text, re.IGNORECASE)
            if matches:
                fail(f"Placeholder pattern '{pattern}' found in {source_label} ({len(matches)} occurrence(s))")
                placeholder_found = True
    if not placeholder_found:
        print("[OK] No placeholder text found.")

    # ── Check: DOI format ────────────────────────────────────────────────────
    print("\n[4] Validating DOI formats ...")
    dois = parse_bib_dois(BIB)
    doi_errors = 0
    for key, doi in dois:
        if not validate_doi(doi):
            fail(f"Invalid DOI format for key '@{key}': '{doi}'")
            doi_errors += 1
    if doi_errors == 0:
        print(f"[OK] All {len(dois)} DOIs match standard format (10.XXXX/...).")

    # ── Check: URL domains ───────────────────────────────────────────────────
    print("\n[5] Validating URL domains ...")
    urls = parse_bib_urls(BIB)
    url_errors = 0
    for key, url in urls:
        if not validate_url_domain(url):
            domain = extract_domain(url)
            fail(f"URL for key '@{key}' points to non-official domain '{domain}': {url}")
            url_errors += 1
    if url_errors == 0:
        print(f"[OK] All {len(urls)} URLs point to recognised official domains.")

    # ── Summary ──────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    if WARNINGS:
        print(f"\nWarnings ({len(WARNINGS)}):")
        for w in WARNINGS:
            print(w)

    if ERRORS:
        print(f"\nErrors ({len(ERRORS)}):")
        for e in ERRORS:
            print(e)
        print("\n[RESULT] VALIDATION FAILED")
        sys.exit(1)
    else:
        if WARNINGS:
            print("\n[RESULT] VALIDATION PASSED with warnings.")
        else:
            print("\n[RESULT] VALIDATION PASSED — all checks OK.")
        sys.exit(0)


if __name__ == "__main__":
    main()
