# Final storage layout

The final Drive layout separates scientific identities from readable physical
folders. Scientific manifests remain authoritative and are not rewritten.

| Logical identity | Physical folder |
| --- | --- |
| `v1_design_extended` | `design_final` |
| `engineering_prevalidation_da9b41bb475921df` | `four_model_pilot` |
| `extended_model_benchmark_94039183260eafaf` | `four_model_inference` |

The mapping is machine-readable in
`configs/storage_layout_manifest.json`. The active notebooks load the standalone
`physioload_storage.py` adapter before loading scientific modules from commit
`50bf63dfc36d6571bc8c14e6288ac5f2582f70a3`. This keeps the recorded algorithms,
experiment ID, Git provenance, and SHA256 values unchanged.

## Active Drive tree

```text
PhysioLoad_AI_Project/
  README.md
  storage_layout_manifest.json
  design_documents/{thesis,poster,experiment_reports,study_guide}/
  references/
  research_protocols/
  code/
  data/
    archives/{fit3d.tar.gz,mpi_inf_3dhp.tar}
    metadata/design_final/
    interim/design_final/{four_model_pilot,static_frames,...}/
    processed/design_final/
    splits/design_final/
  users/berk-can/
    models/{checkpoints,calibrators}/design_final/
    outputs/{predictions,metrics,figures,reports,logs}/design_final/
    outputs/extended_benchmark/design_final/four_model_inference/
```

Older scientific runs are stored outside the active project in
`PhysioLoad_AI_Design_Legacy_Archive`. Dataset archives remain in the active
project and are never moved by cleanup.

## Resume and new-run rules

`RESUME_CURRENT_DESIGN = True` resolves the recorded logical IDs to the clean
physical aliases and never creates a missing experiment folder. A missing
artifact therefore raises an explicit error. In resume mode 01 and 04–08 load saved records without extracting raw data, refitting thresholds, or overwriting scientific artifacts. The completed design aliases are reserved for read-only resume.

A new run requires `RESUME_CURRENT_DESIGN = False`, a separate logical data version such as `v1_design_extended_followup` (physical folder `followup`), and an explicit
`PHYSIOLOAD_NEW_EXPERIMENT_FOLDER`. A new benchmark likewise requires
`PHYSIOLOAD_NEW_BENCHMARK_FOLDER`. Names must be short English `snake_case` and
cannot contain a year, version token, timestamp, or long hash. Each new folder
receives `storage_identity.json`; an identity mismatch blocks reuse.

## Rollback

1. Stop notebook and Colab sessions.
2. Rename each `design_final` version folder back to
   `v1_design_extended`.
3. Rename `four_model_pilot` back to
   `engineering_prevalidation_da9b41bb475921df` and
   `four_model_inference` back to
   `extended_model_benchmark_94039183260eafaf`.
4. Move archived `v1`, old experiment, source backup, and legacy output folders
   from `PhysioLoad_AI_Design_Legacy_Archive` to their recorded original parents.
5. Restore the pre-cleanup `develop` commit if the old path behavior is required.
6. Verify original manifest/SHA256 values before resuming any run.

Do not recompute experiment identities or modify the original scientific
manifests during rollback.


For local execution, set `PHYSIOLOAD_ARTIFACTS_ROOT` to the mounted active project and run `python scripts/run_all_notebooks.py` from a full Git checkout on develop. The runner creates a temporary detached worktree for the pinned source, executes the ten active notebooks, and saves executed copies locally under `outputs/logs/design_final/executed_notebooks`. It leaves the current branch and Drive scientific artifacts unchanged.
