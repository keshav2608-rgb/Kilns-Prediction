# Phase 1 review

## Decisions

- User approved Delhi, a noncommercial project, available cloud GPU access and beginner GIS mentoring.
- Preserve the proposed phase-by-phase review process. Phase 2 is not authorized by finishing setup.
- Delhi NCT is the provisional demo boundary. NCR expansion needs explicit scope and separate jurisdictions.
- Broader training and whole-state holdouts remain undecided until the location audit.
- Python 3.13.15 is already installed; use it for local acquisition/audit tools.
- Keep ML/CUDA dependencies in a separately tested GPU environment in Phase 3.
- Do not write an image/annotation loader until actual files are inspected.

## Observations

- Workspace initially contained no project files and was not a Git repository.
- Python and Git found on PATH; Docker and uv were not found on PATH.
- About 233 GiB disk space available at inspection.
- Global Python does not contain huggingface-hub, pyarrow, rasterio or torch.
- `.venv` creation succeeded. Package installation failed because this session
  forbids network socket access (WinError 10013). No approval escalation was requested.
- Dataset download could not begin. No source SHA, file count or actual schema is claimed.
- There is no full resolved lock yet; `.in` contains exact direct pins only.

## Exit gate

- [x] Project structure, scope config and documentation created.
- [x] Isolated local environment created.
- [x] Acquisition command includes immutable revision and checksum verification.
- [x] Package installation, native import checks and resolved lock completed online.
- [x] Actual dataset downloaded and verified against source hashes.
- [ ] GPU environment validated (scheduled for Phase 3).
- [x] User reviews setup and authorizes Phase 2 ("ya proceed").

Do not mark Phase 1 complete while the installation/download gates remain open.

## Follow-up verification, 2026-12-13

The user ran setup and acquisition successfully in their own terminal.
Rechecked exact pinned versions and native imports in `.venv`; all pass.
`pip check` reports no broken requirements. All four offline integrity tests pass.
The resolved `requirements-laptop.lock.txt` exists; a second fresh install from it
has not been tested. Docker remains unavailable on PATH, deferred until needed.

Independently rehashed each of the three Parquet files against the recorded manifest:
all match. Total size: 3,742,834,436 bytes. Revision:
`48242579f58fbec5b40316f9eb03aac573676f2e`.
No Parquet records, images or labels were decoded during this check.
Phase 1 installation/download gates now pass; Phase 2 remains pending review.
