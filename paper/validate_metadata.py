"""
validate_metadata.py
Validate that key metadata fields (title, version, author, repository URL, DOI)
are consistent across all files that derive from paper/metadata.yaml.

Files checked:
  paper/metadata.yaml          (source of truth)
  CITATION.cff
  README.md
  ARTIFACT.md
  CHANGELOG.md
  paper/preprint.md
  paper/zenodo_metadata.json

Run from the project root:
    python paper/validate_metadata.py
"""

import json
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
METADATA_FILE = ROOT / "paper" / "metadata.yaml"

TARGETS = {
    "CITATION.cff":            ROOT / "CITATION.cff",
    "README.md":               ROOT / "README.md",
    "ARTIFACT.md":             ROOT / "ARTIFACT.md",
    "CHANGELOG.md":            ROOT / "CHANGELOG.md",
    "paper/preprint.md":       ROOT / "paper" / "preprint.md",
    "paper/zenodo_metadata.json": ROOT / "paper" / "zenodo_metadata.json",
}

ERRORS = []
WARNINGS = []


def fail(file: str, msg: str):
    ERRORS.append(f"  [FAIL] {file}: {msg}")


def warn(file: str, msg: str):
    WARNINGS.append(f"  [WARN] {file}: {msg}")


def ok(msg: str):
    print(f"  [OK]  {msg}")


# ── Load source ───────────────────────────────────────────────────────────────
def load_metadata() -> dict:
    with open(METADATA_FILE, encoding="utf-8") as f:
        return yaml.safe_load(f)


# ── Derived expected values ───────────────────────────────────────────────────
def expected_values(meta: dict) -> dict:
    author = meta["authors"][0]
    full_name_family_given = f"{author['family_names']}, {author['given_names']}"
    full_name_given_family = f"{author['given_names']} {author['family_names']}"
    return {
        "title":       meta["title"],
        "version":     meta["version"],
        "repo_url":    meta["repository_url"],
        "zenodo_doi":  meta.get("zenodo_doi"),          # may be None
        "author_fg":   full_name_family_given,           # "Lukman, Lukman"
        "author_gf":   full_name_given_family,           # "Lukman Lukman"
        "release_date": meta["release_date"],
        "license":     meta["license"],
    }


# ── Check helpers ─────────────────────────────────────────────────────────────
def text_contains(text: str, value: str, label: str, file: str, critical: bool = True):
    if value and value not in text:
        if critical:
            fail(file, f"Expected to find '{value}' ({label}) but it was not found.")
        else:
            warn(file, f"Expected to find '{value}' ({label}) but it was not found.")


def no_anonymous(text: str, file: str):
    """Fail if 'Anonymous Author' appears anywhere (case-insensitive)."""
    if re.search(r"anonymous\s+author", text, re.IGNORECASE):
        fail(file, "Contains 'Anonymous Author' — must be replaced with real author metadata.")


def no_fake_doi(text: str, file: str, real_doi: str | None):
    """Warn if a DOI pattern appears that is NOT the real Zenodo DOI or marked as placeholder."""
    found_dois = re.findall(r"10\.\d{4,9}/[^\s\"',\)>]+", text)
    for doi in found_dois:
        doi_clean = doi.rstrip(".,;:)>")
        if real_doi and doi_clean == real_doi:
            continue  # legitimate
        # Check if this DOI is in a reference list (likely legitimate academic DOI)
        if any(prefix in doi_clean for prefix in ["10.1109", "10.48550", "10.5281"]):
            continue  # known legitimate prefixes from bibliography
        warn(file, f"Found DOI-like string '{doi_clean}' — verify it is not fabricated.")


# ── Per-file checks ───────────────────────────────────────────────────────────
def check_citation_cff(path: Path, ev: dict):
    label = "CITATION.cff"
    if not path.exists():
        fail(label, "File not found.")
        return
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    text = path.read_text(encoding="utf-8")

    # Title
    cff_title = data.get("title", "")
    if cff_title != ev["title"]:
        fail(label, f"Title mismatch.\n      metadata.yaml: {ev['title']}\n      CITATION.cff:   {cff_title}")
    else:
        ok(f"CITATION.cff title matches.")

    # Version
    cff_version = str(data.get("version", ""))
    if cff_version != ev["version"]:
        fail(label, f"Version mismatch: metadata.yaml={ev['version']}, CITATION.cff={cff_version}")
    else:
        ok(f"CITATION.cff version matches ({ev['version']}).")

    # Author
    authors = data.get("authors", [])
    if not authors:
        fail(label, "No authors defined.")
    else:
        a = authors[0]
        found_name = f"{a.get('family-names','')}, {a.get('given-names','')}"
        if found_name != ev["author_fg"]:
            fail(label, f"Author name mismatch: metadata.yaml={ev['author_fg']}, CITATION.cff={found_name}")
        else:
            ok(f"CITATION.cff author matches ({ev['author_fg']}).")

    # Repository
    repo = data.get("repository-code", "")
    if repo != ev["repo_url"]:
        fail(label, f"Repository URL mismatch: metadata.yaml={ev['repo_url']}, CITATION.cff={repo}")
    else:
        ok(f"CITATION.cff repository-code matches.")

    # DOI
    if ev["zenodo_doi"]:
        cff_doi = str(data.get("doi", ""))
        if cff_doi != ev["zenodo_doi"]:
            fail(label, f"DOI mismatch: metadata.yaml={ev['zenodo_doi']}, CITATION.cff={cff_doi}")
        else:
            ok(f"CITATION.cff DOI matches ({ev['zenodo_doi']}).")

    no_anonymous(text, label)
    no_fake_doi(text, label, ev["zenodo_doi"])


def check_text_file(path: Path, label: str, ev: dict, checks: list[tuple]):
    """Generic text file checker. checks = [(value, description, critical)]"""
    if not path.exists():
        fail(label, "File not found.")
        return
    text = path.read_text(encoding="utf-8")
    for value, description, critical in checks:
        text_contains(text, value, description, label, critical)
    no_anonymous(text, label)
    no_fake_doi(text, label, ev["zenodo_doi"])


def check_zenodo_json(path: Path, ev: dict):
    label = "paper/zenodo_metadata.json"
    if not path.exists():
        fail(label, "File not found.")
        return
    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    # Title
    json_title = data.get("title", "")
    if json_title != ev["title"]:
        fail(label, f"Title mismatch:\n      metadata.yaml:       {ev['title']}\n      zenodo_metadata.json: {json_title}")
    else:
        ok(f"zenodo_metadata.json title matches.")

    # Author
    creators = data.get("creators", [])
    if not creators:
        fail(label, "No creators defined.")
    else:
        c_name = creators[0].get("name", "")
        if c_name != ev["author_fg"]:
            fail(label, f"Creator name mismatch: metadata.yaml={ev['author_fg']}, json={c_name}")
        else:
            ok(f"zenodo_metadata.json creator name matches.")

    # Version
    json_version = str(data.get("version", ""))
    if json_version != ev["version"]:
        fail(label, f"Version mismatch: metadata.yaml={ev['version']}, json={json_version}")
    else:
        ok(f"zenodo_metadata.json version matches.")

    # DOI field
    if ev["zenodo_doi"]:
        doi_field = data.get("_doi_published", "")
        if doi_field != ev["zenodo_doi"]:
            fail(label, f"_doi_published mismatch: metadata.yaml={ev['zenodo_doi']}, json={doi_field}")
        else:
            ok(f"zenodo_metadata.json _doi_published matches ({ev['zenodo_doi']}).")

    no_anonymous(path.read_text(encoding="utf-8"), label)


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    # Ensure UTF-8 output on Windows terminals
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

    print("=" * 65)
    print("Metadata Consistency Validation Report")
    print("=" * 65)

    if not METADATA_FILE.exists():
        print(f"\n[FAIL] paper/metadata.yaml not found at {METADATA_FILE}")
        sys.exit(1)

    meta = load_metadata()
    ev = expected_values(meta)

    print(f"\nSource: paper/metadata.yaml")
    print(f"  title   : {ev['title'][:70]}...")
    print(f"  version : {ev['version']}")
    print(f"  author  : {ev['author_fg']}")
    print(f"  repo    : {ev['repo_url']}")
    print(f"  doi     : {ev['zenodo_doi'] or '(null — not yet published)'}")

    # ── CITATION.cff ──────────────────────────────────────────────────────────
    print("\n── CITATION.cff ──")
    check_citation_cff(TARGETS["CITATION.cff"], ev)

    # ── README.md ─────────────────────────────────────────────────────────────
    print("\n-- README.md --")
    # README uses the short title as heading; check for subtitle and key metadata
    check_text_file(TARGETS["README.md"], "README.md", ev, [
        ("Safety-Aware Fallback",  "title fragment (subtitle)",       True),
        (ev["version"],            "version",                          True),
        (ev["repo_url"],           "repository URL",                   True),
        (ev["author_fg"],          "author name (family, given)",      True),
        (ev["zenodo_doi"],         "Zenodo DOI",                       bool(ev["zenodo_doi"])),
    ])
    ok("README.md checked.")


    # ── ARTIFACT.md ───────────────────────────────────────────────────────────
    print("\n── ARTIFACT.md ──")
    check_text_file(TARGETS["ARTIFACT.md"], "ARTIFACT.md", ev, [
        (ev["version"],    "version",          True),
        (ev["repo_url"],   "repository URL",   True),
        (ev["author_fg"],  "author name",      True),
        (ev["zenodo_doi"], "Zenodo DOI",       bool(ev["zenodo_doi"])),
        (ev["license"],    "license",          True),
    ])
    ok("ARTIFACT.md checked.")

    # ── CHANGELOG.md ──────────────────────────────────────────────────────────
    print("\n── CHANGELOG.md ──")
    check_text_file(TARGETS["CHANGELOG.md"], "CHANGELOG.md", ev, [
        (f"[{ev['version']}]", "version entry",  True),
        (ev["release_date"],   "release date",    True),
    ])
    ok("CHANGELOG.md checked.")

    # ── paper/preprint.md ─────────────────────────────────────────────────────
    print("\n── paper/preprint.md ──")
    check_text_file(TARGETS["paper/preprint.md"], "paper/preprint.md", ev, [
        (ev["title"][:50],   "title (first 50 chars)",     True),
        (ev["author_fg"],    "author name",                 True),
        (ev["version"],      "version",                     True),
        (ev["zenodo_doi"],   "Zenodo DOI",                  bool(ev["zenodo_doi"])),
        (ev["repo_url"],     "repository URL",              True),
    ])
    ok("paper/preprint.md checked.")

    # ── paper/zenodo_metadata.json ────────────────────────────────────────────
    print("\n── paper/zenodo_metadata.json ──")
    check_zenodo_json(TARGETS["paper/zenodo_metadata.json"], ev)

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n" + "=" * 65)
    if WARNINGS:
        print(f"\nWarnings ({len(WARNINGS)}):")
        for w in WARNINGS:
            print(w)

    if ERRORS:
        print(f"\nErrors ({len(ERRORS)}):")
        for e in ERRORS:
            print(e)
        print("\n[RESULT] METADATA VALIDATION FAILED")
        sys.exit(1)
    else:
        if WARNINGS:
            print("\n[RESULT] METADATA VALIDATION PASSED with warnings.")
        else:
            print("\n[RESULT] METADATA VALIDATION PASSED — all files consistent.")
        sys.exit(0)


if __name__ == "__main__":
    main()
