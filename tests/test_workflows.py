"""The workflows pin what they run, and the release tests against the same Redis as CI."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = sorted((ROOT / ".github/workflows").glob("*.yml"))


def test_every_action_is_pinned_to_a_commit():
    for wf in WORKFLOWS:
        for ref in re.findall(r"uses:\s*(\S+)", wf.read_text()):
            assert re.search(r"@[0-9a-f]{40}$", ref), f"{wf.name}: {ref}"


def test_every_service_image_is_pinned_to_a_digest():
    for wf in WORKFLOWS:
        for image in re.findall(r"^\s+image:\s*(\S+)", wf.read_text(), re.M):
            assert "@sha256:" in image, f"{wf.name}: {image}"


def test_the_release_tests_against_the_redis_ci_uses():
    def redis(name):
        return re.search(r"image:\s*(redis:\S+)", (ROOT / ".github/workflows" / name).read_text()).group(1)
    assert redis("release.yml") == redis("ci.yml")


def test_the_release_refuses_a_tag_that_is_not_the_package_version():
    text = (ROOT / ".github/workflows/release.yml").read_text()
    assert 'test "v${version}" = "$GITHUB_REF_NAME"' in text


def test_the_kind_test_uses_the_shipped_manifests_and_its_own_context():
    script = (ROOT / "hack/e2e-kind.sh").read_text()
    assert "deploy/redis.yaml" in script and "deploy/semcache.yaml" in script
    assert 'ctx="kind-$KIND_CLUSTER"' in script and "kubectl --context \"$ctx\"" in script
    assert re.search(r"^kubectl (?!--context)", script, re.M) is None      # never the current context
    env = dict(line.split("=", 1) for line in (ROOT / "hack/e2e-kind.env").read_text().splitlines()
               if line and not line.startswith("#"))
    assert "@sha256:" in env["KIND_NODE_IMAGE"] and len(env["KIND_SHA256_LINUX_AMD64"]) == 64


def test_release_notes_are_the_changelog_section_with_absolute_links():
    import importlib.util
    spec = importlib.util.spec_from_file_location("release_notes", ROOT / "hack/release_notes.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    changelog = "# Changelog\n\n## [0.3.1] - 2026-12-15\n\n### Fixed\n\n- a\n\n## [0.3.0] - 2026-12-14\n\n- b\n"
    out = mod.notes("v0.3.1", "o/r", "sha256:abc", changelog)
    assert out.startswith("### Fixed\n\n- a\n\n---")
    assert "- b" not in out and "](CHANGELOG.md)" not in out
    assert "[CHANGELOG.md](https://github.com/o/r/blob/v0.3.1/CHANGELOG.md)" in out
    assert "`ghcr.io/o/r@sha256:abc`" in out
    import pytest
    with pytest.raises(SystemExit, match="no section for 0.3.2"):
        mod.notes("v0.3.2", "o/r", "sha256:abc", changelog)
    # every released version has a section the workflow can publish
    text = (ROOT / "CHANGELOG.md").read_text()
    for version in re.findall(r"^## \[(\d+\.\d+\.\d+)\]", text, re.M):
        assert mod.section(text, version), version
    assert 'python hack/release_notes.py "$GITHUB_REF_NAME"' in (ROOT / ".github/workflows/release.yml").read_text()


def test_the_readme_tests_section_names_what_ci_runs():
    ci = (ROOT / ".github/workflows/ci.yml").read_text()
    section = (ROOT / "README.md").read_text().split("## Tests", 1)[1].split("\n## ", 1)[0]
    for script in ("hack/e2e-local.sh", "hack/e2e-kind.sh"):
        assert script in section and script in ci, script
    assert "promtool" in section and "promtool" in ci
    assert "ruff check" in ci and "osv" in ci.lower() and "docker build" in ci


def test_a_failing_test_run_fails_the_build():
    # GitHub runs a step without an explicit shell as `bash -e`, without pipefail: `pytest | tee` then exits with
    # tee's status, 0, and failing tests passed the build. An explicit `shell: bash` adds -o pipefail.
    for wf in WORKFLOWS:
        text = wf.read_text()
        if re.search(r"^\s+pytest .*\| tee ", text, re.M):
            assert re.search(r"^defaults:\n  run:\n    shell: bash$", text, re.M), wf.name
