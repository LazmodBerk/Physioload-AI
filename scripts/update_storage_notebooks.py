"""Apply the central storage adapter to the active design notebooks."""
from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ACTIVE = (
    "00_environment_check",
    "01_dataset_inventory",
    "02_static_frame_selection",
    "02c_extended_design_review",
    "03b_extended_design_benchmark",
    "04_biomechanics",
    "05_uncertainty_propagation",
    "06_quality_gate_training",
    "07_physical_validity_and_impact_map",
    "08_evaluation_reporting",
)


def _replace(source: str, old: str, new: str, *, required: bool = False) -> str:
    if old not in source:
        if required:
            raise ValueError(f"required notebook pattern missing: {old[:80]!r}")
        return source
    return source.replace(old, new)


def update_notebook(path: Path) -> None:
    notebook = json.loads(path.read_text(encoding="utf-8"))
    bootstrap = next(
        cell for cell in notebook["cells"]
        if cell["cell_type"] == "code"
        and "PINNED_EXPERIMENT" in "".join(cell["source"])
    )
    source = "".join(bootstrap["source"])
    if "storage_layout.apply_storage_layout" in source:
        source = source.replace(
            '''storage_adapter_path = (
    Path("/content/physioload_storage.py")
    if "google.colab" in sys.modules
    else code_root / "physioload_storage.py"
)''',
            '''storage_adapter_path = Path(os.environ.get(
    "PHYSIOLOAD_STORAGE_ADAPTER",
    "/content/physioload_storage.py"
    if "google.colab" in sys.modules
    else str(code_root / "physioload_storage.py"),
)).expanduser().resolve()''',
        )
        bootstrap["source"] = source.splitlines(keepends=True)
        path.write_text(
            json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
        )
        return
    source = _replace(
        source,
        'PINNED_EXPERIMENT = "engineering_prevalidation_da9b41bb475921df"\n',
        'PINNED_EXPERIMENT = "engineering_prevalidation_da9b41bb475921df"\n'
        'PINNED_BENCHMARK = "extended_model_benchmark_94039183260eafaf"\n',
        required=True,
    )
    pinned_checkout = '''    if RESUME_CURRENT_DESIGN:
        subprocess.run(["git", "-C", str(colab_checkout), "fetch", "--depth", "1",
                        "origin", PINNED_COMMIT], check=True)
        subprocess.run(["git", "-C", str(colab_checkout), "checkout", "--detach",
                        PINNED_COMMIT], check=True)
'''
    adapter_checkout = '''    # The storage adapter stays on develop while scientific modules use the pinned commit.
    subprocess.run(["git", "-C", str(colab_checkout), "fetch", "--depth", "1",
                    "origin", "develop"], check=True)
    storage_adapter_path = Path("/content/physioload_storage.py")
    storage_adapter_path.write_text(
        subprocess.check_output(
            ["git", "-C", str(colab_checkout), "show", "FETCH_HEAD:physioload_storage.py"],
            text=True,
        ),
        encoding="utf-8",
    )
''' + pinned_checkout
    if pinned_checkout in source:
        source = source.replace(pinned_checkout, adapter_checkout)
    else:
        commented = pinned_checkout.replace(
            "    if RESUME_CURRENT_DESIGN:\n",
            "    if RESUME_CURRENT_DESIGN:\n"
            "        # A fresh clone cannot use --branch with a commit SHA. Fetch and pin it.\n",
            1,
        )
        source = _replace(source, commented, adapter_checkout, required=True)
    marker = 'importlib.invalidate_caches()\n'
    load_adapter = '''importlib.invalidate_caches()

storage_adapter_path = (
    Path("/content/physioload_storage.py")
    if "google.colab" in sys.modules
    else code_root / "physioload_storage.py"
)
if not storage_adapter_path.is_file():
    raise FileNotFoundError("Merkezi depolama adaptörü eksik: " + str(storage_adapter_path))
storage_spec = importlib.util.spec_from_file_location("physioload_storage_active", storage_adapter_path)
storage_layout = importlib.util.module_from_spec(storage_spec)
storage_spec.loader.exec_module(storage_layout)

'''
    if marker not in source:
        raise ValueError("notebook cache-invalidation marker missing")
    before, after = source.rsplit(marker, 1)
    source = before + load_adapter + after
    setup_old = 'env = setup_environment(root=code_root, raw_data_root=cache_root, processed_version=processed_version)\n'
    setup_new = '''base_env = setup_environment(
    root=code_root,
    raw_data_root=cache_root,
    processed_version=processed_version,
    create_dirs=False,
)
env = storage_layout.apply_storage_layout(base_env)
env.ensure_directories()
'''
    source = _replace(source, setup_old, setup_new, required=True)

    directory_replacements = {
        'prediction_dir = env.predictions_dir / experiment_id':
            'prediction_dir = env.experiment_dir(env.predictions_dir, experiment_id, resume_current=RESUME_CURRENT_DESIGN)',
        'metric_dir = env.metrics_dir / experiment_id':
            'metric_dir = env.experiment_dir(env.metrics_dir, experiment_id, resume_current=RESUME_CURRENT_DESIGN)',
        'calibrator_dir = env.calibrators_dir / experiment_id':
            'calibrator_dir = env.experiment_dir(env.calibrators_dir, experiment_id, resume_current=RESUME_CURRENT_DESIGN)',
        'report_dir = env.reports_dir / experiment_id':
            'report_dir = env.experiment_dir(env.reports_dir, experiment_id, resume_current=RESUME_CURRENT_DESIGN)',
        'figure_dir = env.figures_dir / experiment_id':
            'figure_dir = env.experiment_dir(env.figures_dir, experiment_id, resume_current=RESUME_CURRENT_DESIGN)',
        'interim_version_dir = env.interim_dir / experiment_id':
            'interim_version_dir = env.experiment_dir(env.interim_dir, experiment_id, resume_current=RESUME_CURRENT_DESIGN)',
    }
    for old, new in directory_replacements.items():
        source = _replace(source, old, new)
    mkdir_old = '''for directory in (prediction_dir, metric_dir, calibrator_dir, report_dir, figure_dir, interim_version_dir):
    directory.mkdir(parents=True, exist_ok=True)
'''
    mkdir_new = '''if not RESUME_CURRENT_DESIGN:
    for directory in (prediction_dir, metric_dir, calibrator_dir, report_dir, figure_dir, interim_version_dir):
        directory.mkdir(parents=True, exist_ok=True)
'''
    source = _replace(source, mkdir_old, mkdir_new)
    bootstrap["source"] = source.splitlines(keepends=True)

    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        code = "".join(cell["source"])
        code = code.replace(
            'env.checkpoints_dir / experiment_id',
            'env.experiment_dir(env.checkpoints_dir, experiment_id, resume_current=RESUME_CURRENT_DESIGN)',
        )
        code = code.replace(
            'env.outputs_dir/"extended_benchmark"/env.processed_version/run_id',
            'env.benchmark_dir(run_id, resume_current=RESUME_CURRENT_DESIGN)',
        )
        cell["source"] = code.splitlines(keepends=True)

    path.write_text(
        json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )


def main() -> None:
    for name in ACTIVE:
        path = ROOT / "notebooks" / f"{name}.ipynb"
        update_notebook(path)
        print("updated", path.name)


if __name__ == "__main__":
    main()
