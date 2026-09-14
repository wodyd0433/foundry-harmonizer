"""Repository-level guard for the VW Group Field Action scope.

DISABLED ON MASTER — kept as a record of the scope that was reviewed, not deleted.

This guard existed to prove, while the VW Group Field Action email-intake branch was
in review, that the branch touched no production file outside its own two modules. It
did that by diffing every path under ``myproject/`` against ``_MAIN_BASE``, a Harmonizer
main head frozen at the start of that synchronization, and asserting the diff stayed
within ``_ALLOWED_PRODUCTION_CHANGES``.

That branch merged in 26b2966, and the guard merged along with it. On master the check
can no longer do its job: ``_MAIN_BASE`` stays pinned to the pre-merge commit while
master keeps moving, so the diff grows with every subsequent change and the assertion
fails for work that has nothing to do with VW Field Action. The first commit after the
merge (the invoice ingestion status transform) tripped it, and any later change under
``myproject/`` would have tripped it too — the check was red for everyone, not just for
one author.

It is skipped rather than deleted so the reviewed scope stays on the record, and skipped
rather than commented out so it keeps appearing in CI output with its reason instead of
quietly rotting.

To revive this as a branch-scope guard, re-pin ``_MAIN_BASE`` to the merge base of the
branch under review and refresh ``_ALLOWED_PRODUCTION_CHANGES`` for that branch.
"""

from pathlib import Path
import subprocess

import pytest

# Frozen Harmonizer main head observed at final synchronization start. CI clones
# do not expose an origin/master remote-tracking ref, so compare to this SHA.
_MAIN_BASE = "17349191e47db2c571b4a196d7eab20c408c14ae"
_PRODUCTION_ROOT = "transforms-python/src/myproject/"
_ALLOWED_PRODUCTION_CHANGES = {
    "transforms-python/src/myproject/datasets/vw/field_action/create_repair_event_table.py",
    "transforms-python/src/myproject/datasets/vw/field_action/create_warranty_table.py",
}
_PROHIBITED_OEM_PATH_PARTS = {
    "/bmw/",
    "/fca/",
    "/fca_gsw/",
    "/ford/",
    "/gm/",
    "/hkmc/",
    "/jlr/",
    "/psa/",
    "/rsa/",
    "/volvo/",
}


def _repository_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _changed_production_paths() -> set[str]:
    completed = subprocess.run(
        [
            "git",
            "diff",
            "--name-only",
            f"{_MAIN_BASE}...HEAD",
            "--",
            _PRODUCTION_ROOT,
        ],
        cwd=_repository_root(),
        check=True,
        capture_output=True,
        text=True,
    )
    return {path for path in completed.stdout.splitlines() if path}


@pytest.mark.skip(
    reason=(
        "Branch-scope guard for the VW Field Action review, merged in 26b2966. "
        "_MAIN_BASE is pinned to the pre-merge commit, so on master the diff grows "
        "with every unrelated change and the assertion can never pass again. "
        "Re-pin _MAIN_BASE and the allowlist to revive it for another branch."
    )
)
def test_only_vw_fa_production_paths_differ_from_synchronized_master():
    changed = _changed_production_paths()

    assert changed <= _ALLOWED_PRODUCTION_CHANGES
    assert not {
        path
        for path in changed
        if any(part in f"/{path.lower()}" for part in _PROHIBITED_OEM_PATH_PARTS)
    }
