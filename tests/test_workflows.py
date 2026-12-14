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
