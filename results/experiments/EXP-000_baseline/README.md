# EXP-000_baseline: preserved original experiment

Preservation and audit date: 2026-12-07. Original experiment date reported in existing narrative: 2026-11-23; exact per-fit wall-clock timestamps unavailable.

This directory separates byte-identical copied evidence in evidence/ from new, clearly labeled audit derivations at the directory root. manifest.json records each source path, absolute path, size, source mtime and SHA256. Copy digests were checked against source before and after copying. No missing measurements were invented.

Copied 194 files (1,575,415,898 bytes). Full trained artifacts and all 68 extracted raw files are included. The original compressed archive is hash-referenced at its original local path to avoid duplication. The virtual environment and pretrained HF cache are not duplicated; requirements, original environment, fine-tuned tokenizers/weights and pinned initial revision are preserved.

Read dataset_label_audit.md, classification_evaluation_report.md and routing_evaluation_report.md. Machine-readable verification tables and full effective configuration records accompany them. Original result files remain in evidence/results/; existing top-level results and model directories have not been overwritten.

## Integrity findings

Historical checksum comparisons: 150; mismatches: 0. A historical mismatch is reported rather than repaired. See historical_integrity_checks.csv and audit_summary.json. Line-ending differences or post-run documentation edits can change source hashes without changing saved predictions; the mismatch alone does not establish the cause.

## Read-only verification

```powershell
.\.venv\Scripts\python.exe scripts/audit_baseline.py --verify-only
```

Add `--check-sources` only while the original live artifacts are expected to remain unchanged. After future authorized experiments overwrite live locations, the snapshot itself should still verify without that flag. A default repeat invocation verifies the existing snapshot and never refreshes it. To correct an audit mistake, append a separately named dated addendum; do not edit preserved evidence.

The audit uses only saved labels/predictions/outcomes. No model is loaded or executed. New audit calculations are verification, not new experimental performance measurements. Do not run the legacy training pipeline for future work until experiment-specific output isolation has been separately authorized.

STEP 1 stops here. No optimization or subsequent experiment is authorized by this snapshot.
