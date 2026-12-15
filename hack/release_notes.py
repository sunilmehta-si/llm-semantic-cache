"""Release notes for a tag: the CHANGELOG's section for that version, then the image and how to verify it.

Usage: python hack/release_notes.py v0.3.1 OWNER/REPO sha256:DIGEST > notes.md
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def section(changelog: str, version: str) -> str:
    """The text under '## [version]' up to the next '## [' heading, without the heading. Empty if there is none."""
    m = re.search(rf"^## \[{re.escape(version)}\][^\n]*\n(.*?)(?=^## \[|\Z)", changelog, re.M | re.S)
    return m.group(1).strip() if m else ""


def notes(tag: str, repo: str, digest: str, changelog: str) -> str:
    version = tag.removeprefix("v")
    body = section(changelog, version)
    if not body:
        raise SystemExit(f"CHANGELOG.md has no section for {version}")
    url = f"https://github.com/{repo}/blob/{tag}/CHANGELOG.md"
    return (f"{body}\n\n---\n\nImage: `ghcr.io/{repo}@{digest}`\n\n"
            f"Verify the image: `gh attestation verify oci://ghcr.io/{repo}:{tag} --repo {repo}`\n\n"
            f"Every release: [CHANGELOG.md]({url})\n")


if __name__ == "__main__":
    tag, repo, digest = sys.argv[1:4]
    sys.stdout.write(notes(tag, repo, digest, (ROOT / "CHANGELOG.md").read_text()))
