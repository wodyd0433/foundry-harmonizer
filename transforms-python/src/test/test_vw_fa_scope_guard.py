"""Repository-level guard for the VW Group Field Action scope."""

from pathlib import Path
import subprocess

# Frozen Harmonizer main head observed at final synchronization start. CI clones
# do not expose an origin/master remote-tracking ref, so compare to this SHA.
_MAIN_BASE = "ae21b2f796343c43fe06ff0a90481bdddc8e92be"
_PRODUCTION_ROOT = "transforms-python/src/myproject/"
_ALLOWED_PRODUCTION_CHANGES = {
    "transforms-python/src/myproject/datasets/merge/merge_invoice.py",
    "transforms-python/src/myproject/datasets/merge/merge_invoice_claim_link.py",
    "transforms-python/src/myproject/datasets/merge/merge_invoice_project_link.py",
    "transforms-python/src/myproject/datasets/merge/merge_invoice_validation_aggregate.py",
    "transforms-python/src/myproject/datasets/vw/field_action/_constants.py",
    "transforms-python/src/myproject/datasets/vw/field_action/create_harmonized_table.py",
    "transforms-python/src/myproject/datasets/vw/field_action/create_invoice_table.py",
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


def test_only_vw_fa_and_append_only_merge_production_paths_differ_from_main():
    changed = _changed_production_paths()

    assert changed <= _ALLOWED_PRODUCTION_CHANGES
    assert not {
        path
        for path in changed
        if any(part in f"/{path.lower()}" for part in _PROHIBITED_OEM_PATH_PARTS)
    }
