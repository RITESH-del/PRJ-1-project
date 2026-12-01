"""Unified ``tb`` CLI (data, train, eval, ensemble, report, dashboard)."""

from __future__ import annotations

import json
import logging
import tomllib
from pathlib import Path
from typing import Annotated, Optional

import typer

app = typer.Typer(
    name="tb",
    help=(
        "TB Chest X-Ray Detection unified CLI "
        "(data | train | eval | embed | ensemble | report | dashboard)."
    ),
    no_args_is_help=True,
)
data_app = typer.Typer(help="Dataset building and leakage validation.")
dashboard_app = typer.Typer(help="Results index and dashboard commands.")
queue_app = typer.Typer(help="Lock-directory GPU job queue.")
app.add_typer(data_app, name="data")
app.add_typer(dashboard_app, name="dashboard")
app.add_typer(queue_app, name="queue")


def _fail(exc: Exception, code: int = 1) -> None:
    typer.echo(f"Error: {exc}", err=True)
    raise typer.Exit(code=code)


@data_app.command("build")
def data_build(
    config: Annotated[
        Optional[Path],
        typer.Option("--config", help="TOML configuration file."),
    ] = None,
    seed: Annotated[
        Optional[int],
        typer.Option("--seed", help="Override deterministic split seed."),
    ] = None,
) -> None:
    """Build manifest, dedup report, and patient-grouped splits."""
    from tb_detection.core.config import load_config
    from tb_detection.core.data.make_dataset import build_dataset

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )
    try:
        overrides = {"default_seed": seed} if seed is not None else None
        cfg = load_config(config, overrides=overrides)
        counts = build_dataset(cfg.raw_dir, cfg.processed_dir, config=cfg)
        typer.echo(json.dumps(counts, indent=2))
    except Exception as exc:
        _fail(exc, code=2)


@data_app.command("validate")
def data_validate(
    split: Annotated[
        Optional[Path],
        typer.Option(
            "--split",
            help="Path to split_ref.json, manifest.csv, or processed dir.",
        ),
    ] = None,
    processed_dir: Annotated[
        Path,
        typer.Option("--processed-dir", help="Processed dataset directory."),
    ] = Path("data/processed"),
    report: Annotated[
        Optional[Path],
        typer.Option("--report", help="Optional validation report path."),
    ] = None,
) -> None:
    """Run patient and perceptual-hash leakage validator (exits non-zero)."""
    from tb_detection.core.data.validate import (
        validate_dataset,
        validate_split_ref,
    )

    try:
        if split is not None:
            if split.is_dir():
                res = validate_dataset(processed_dir=split, report_path=report)
            else:
                res = validate_split_ref(split)
        else:
            res = validate_dataset(
                processed_dir=processed_dir, report_path=report
            )
    except Exception as exc:
        _fail(exc, code=2)

    typer.echo(json.dumps(res.as_dict(), indent=2))
    if not res.is_valid:
        raise typer.Exit(code=1)


@data_app.command("manifest")
def data_manifest(
    raw_dir: Annotated[
        Path,
        typer.Option("--raw-dir", help="Immutable raw ZIP directory."),
    ] = Path("data/raw"),
    out_dir: Annotated[
        Path,
        typer.Option("--out-dir", help="Canonical manifest output directory."),
    ] = Path("data/v2"),
    scheme: Annotated[
        Optional[str],
        typer.Option(
            "--scheme",
            help="Optional split scheme (pooled | loso_shenzhen | ...).",
        ),
    ] = None,
    seed: Annotated[
        int,
        typer.Option("--seed", help="Split seed."),
    ] = 42,
) -> None:
    """Build ``manifest.parquet``, ``dedup_report.csv``, and split refs."""
    from tb_detection.core.data.splits import (
        build_canonical_manifest,
        build_split_file,
    )

    try:
        pq = build_canonical_manifest(raw_dir, out_dir)
        out: dict[str, str] = {"manifest": str(pq)}
        if scheme is not None:
            sref = build_split_file(
                pq, scheme=scheme, seed=seed, out_dir=out_dir / "splits"
            )
            out["split_ref"] = str(sref)
        typer.echo(json.dumps(out, indent=2))
    except Exception as exc:
        _fail(exc, code=2)


@app.command("train")
def train_command(
    config: Annotated[
        Optional[Path],
        typer.Option("--config", help="TOML configuration file."),
    ] = None,
    data_dir: Annotated[
        Optional[Path],
        typer.Option("--data-dir", help="Processed dataset directory."),
    ] = None,
    output_dir: Annotated[
        Optional[Path],
        typer.Option("--output-dir", help="Checkpoint output directory."),
    ] = None,
    model_name: Annotated[
        Optional[str],
        typer.Option("--model-name", help="Backbone identifier."),
    ] = None,
    transform_mode: Annotated[
        Optional[str],
        typer.Option("--transform-mode", help="Versioned transform mode."),
    ] = None,
    epochs: Annotated[
        Optional[int],
        typer.Option("--epochs", help="Training epochs."),
    ] = None,
    batch_size: Annotated[
        Optional[int],
        typer.Option("--batch-size", help="Batch size."),
    ] = None,
    seed: Annotated[
        Optional[int],
        typer.Option("--seed", help="Random seed."),
    ] = None,
    resume_from: Annotated[
        Optional[Path],
        typer.Option("--resume-from", help="Resume from last_checkpoint.pt."),
    ] = None,
) -> None:
    """Train one run with provenance, warmup, and epoch checkpointing."""
    from tb_detection.core.config import load_model_config
    from tb_detection.core.train.trainer import TrainConfig, train_model

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    overrides: dict[str, object] = {}
    mapping = {
        "model.data_dir": str(data_dir) if data_dir else None,
        "model.output_dir": str(output_dir) if output_dir else None,
        "model.name": model_name,
        "model.transform_mode": transform_mode,
        "model.epochs": epochs,
        "model.batch_size": batch_size,
        "model.seed": seed,
    }
    for key, val in mapping.items():
        if val is not None:
            overrides[key] = val

    try:
        if config is not None and config.is_file():
            raw_toml = tomllib.loads(config.read_text(encoding="utf-8"))
            if "experiment" in raw_toml or (
                "run_id" in raw_toml and "approach" in raw_toml
            ):
                from tb_detection.core.tracking.registry import (
                    build_results_index,
                )
                from tb_detection.core.train.approach_runner import (
                    ExperimentConfig,
                    run_experiment,
                )

                ecfg = ExperimentConfig.from_toml(config)
                if epochs is not None:
                    ecfg.epochs = epochs
                if batch_size is not None:
                    ecfg.batch_size = batch_size
                if seed is not None:
                    ecfg.seed = seed
                metrics = run_experiment(ecfg)
                build_results_index(ecfg.results_root)
                typer.echo(json.dumps(metrics, indent=2))
                return

        mcfg = load_model_config(config, overrides=overrides)
        tcfg = TrainConfig(
            data_dir=mcfg.data_dir,
            output_dir=mcfg.output_dir,
            model_name=mcfg.model_name,
            epochs=mcfg.epochs,
            batch_size=mcfg.batch_size,
            learning_rate=mcfg.learning_rate,
            freeze_backbone=mcfg.freeze_backbone,
            train_top_k=mcfg.train_top_k,
            backbone_lr=mcfg.backbone_lr,
            layer_decay=mcfg.layer_decay,
            warmup_ratio=mcfg.warmup_ratio,
            augment=mcfg.augment,
            weight_decay=mcfg.weight_decay,
            label_smoothing=mcfg.label_smoothing,
            device=mcfg.device,
            num_workers=mcfg.num_workers,
            seed=mcfg.seed,
            patience=mcfg.patience,
            monitor_metric=mcfg.monitor_metric,
            auto_class_weights=mcfg.auto_class_weights,
            pos_weight=mcfg.pos_weight,
            dual_representation=mcfg.dual_representation,
            transform_mode=mcfg.transform_mode,
            mask_mode=mcfg.mask_mode,
            target_size=mcfg.target_size,
            pretrained_weights=mcfg.pretrained_weights,
            deterministic=mcfg.deterministic,
            resume_from=resume_from,
        )
        _, history = train_model(tcfg)
        typer.echo(json.dumps(history, indent=2))
    except Exception as exc:
        _fail(exc, code=2)


@app.command("eval")
def eval_command(
    run: Annotated[
        Optional[Path],
        typer.Option(
            "--run", help="Run directory containing predictions.csv."
        ),
    ] = None,
    recompute: Annotated[
        bool,
        typer.Option(
            "--recompute", help="Recompute metrics from predictions.csv."
        ),
    ] = False,
    model_path: Annotated[
        Optional[Path],
        typer.Option("--model-path", help="Checkpoint file or directory."),
    ] = None,
    data_dir: Annotated[
        Path,
        typer.Option("--data-dir", help="Processed dataset directory."),
    ] = Path("data/processed"),
    split: Annotated[
        str,
        typer.Option("--split", help="Dataset split ('val' or 'test')."),
    ] = "test",
    transform_mode: Annotated[
        str,
        typer.Option("--transform-mode", help="Versioned transform mode."),
    ] = "otsu_nov21",
    target_size: Annotated[
        Optional[int],
        typer.Option("--target-size", help="Square input size override."),
    ] = None,
    batch_size: Annotated[
        int,
        typer.Option("--batch-size", help="Evaluation batch size."),
    ] = 32,
    device: Annotated[
        str,
        typer.Option("--device", help="Device ('auto', 'cuda', 'cpu')."),
    ] = "auto",
    out_dir: Annotated[
        Optional[Path],
        typer.Option(
            "--out-dir", help="Output directory for predictions and JSON."
        ),
    ] = None,
) -> None:
    """Evaluate a checkpoint or recompute metrics from ``predictions.csv``."""
    from torch.utils.data import DataLoader

    from tb_detection.core.eval.metrics import (
        evaluate_model,
        recompute_metrics_from_predictions,
    )
    from tb_detection.core.models.registry import load_trained_model
    from tb_detection.core.train.trainer import TBDataset, get_device

    try:
        has_preds = run is not None and (run / "predictions.csv").is_file()
        if recompute or has_preds:
            if run is None:
                raise ValueError("--run is required with --recompute")
            metrics_path = run / "metrics.json"
            if metrics_path.is_file():
                existing = json.loads(metrics_path.read_text(encoding="utf-8"))
                if existing.get("schema_version") == 1 and "split" in existing:
                    from tb_detection.core.eval.harness import (
                        RunMetadata,
                        evaluate_run,
                    )

                    sp = existing["split"]
                    meta = RunMetadata(
                        run_id=existing["run_id"],
                        approach=existing["approach"],
                        model=existing["model"],
                        pretraining=existing.get("pretraining", "unknown"),
                        augmentation=existing.get("augmentation", "none"),
                        finetune_depth=existing.get("finetune_depth", "full"),
                        scheme=sp.get("scheme", "pooled"),
                        split_hash=sp.get("split_hash", ""),
                        seed=int(sp.get("seed", 42)),
                        train_sources=tuple(existing.get("train_sources", [])),
                        test_sources=tuple(existing.get("test_sources", [])),
                        threshold_used=existing.get("threshold", {}).get(
                            "used", "youden"
                        ),
                        contaminated_sources=tuple(
                            existing.get("flags", {}).get(
                                "contaminated_sources", []
                            )
                        ),
                        reproduction_status=existing.get("flags", {}).get(
                            "reproduction_status", "original"
                        ),
                    )
                    metrics = evaluate_run(run, meta, recompute=True)
                    typer.echo(json.dumps(metrics, indent=2))
                    return
            metrics = recompute_metrics_from_predictions(
                run / "predictions.csv"
            )
            typer.echo(json.dumps(metrics, indent=2))
            return

        if model_path is None:
            raise ValueError("Provide --model-path or --run --recompute")
        dev = get_device(device)
        model = load_trained_model(model_path, device=dev)
        size_pair = (target_size, target_size) if target_size else None
        ds = TBDataset(
            data_dir,
            split=split,
            augment=False,
            target_size=size_pair,
            transform_mode=transform_mode,
        )
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
        pred_csv = (out_dir / "predictions.csv") if out_dir else None
        metrics, _, _, _ = evaluate_model(
            model,
            loader,
            dev,
            predictions_csv_path=pred_csv,
            split_name=split,
        )
        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / f"metrics_{split}.json").write_text(
                json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
            )
        typer.echo(json.dumps(metrics, indent=2))
    except Exception as exc:
        _fail(exc, code=2)


@app.command("embed")
def embed_command(
    config: Annotated[
        Optional[Path],
        typer.Option("--config", help="TOML configuration file."),
    ] = None,
    model_tag: Annotated[
        str,
        typer.Option(
            "--model-tag", help="Foundation spec tag (e.g. xrv_chex)."
        ),
    ] = "xrv_chex",
    split_ref: Annotated[
        Path,
        typer.Option("--split", help="Split reference JSON path."),
    ] = Path("data/v2/splits/pooled_s42/split_ref.json"),
    cache_dir: Annotated[
        Path,
        typer.Option("--cache-dir", help="Embedding cache output folder."),
    ] = Path("results/a3_foundation/_cache"),
) -> None:
    """Extract and cache frozen embeddings for Phase 4 and Phase 6."""
    from tb_detection.approaches.a3_foundation.suite import (
        A3_FOUNDATION_MODELS,
        extract_manifest_embeddings,
    )

    try:
        if config is not None and config.is_file():
            raw = tomllib.loads(config.read_text(encoding="utf-8"))
            emb_cfg = raw.get("embed", raw)
            model_tag = str(emb_cfg.get("model_tag", model_tag))
            split_ref = Path(emb_cfg.get("split_ref_path", split_ref))
            cache_dir = Path(emb_cfg.get("cache_dir", cache_dir))
        specs = {s.tag: s for s in A3_FOUNDATION_MODELS}
        if model_tag not in specs:
            raise ValueError(
                f"Unknown model_tag '{model_tag}'. Choices: {sorted(specs)}"
            )
        out = extract_manifest_embeddings(
            specs[model_tag], split_ref, cache_dir / f"{model_tag}.npz"
        )
        typer.echo(
            json.dumps({"cache_path": str(out), "model_tag": model_tag})
        )
    except Exception as exc:
        _fail(exc, code=2)


@app.command("ensemble")
def ensemble_command(
    config: Annotated[
        Path,
        typer.Option("--config", help="Ensemble TOML configuration file."),
    ],
) -> None:
    """Build one ensemble strictly from saved predictions.csv or caches."""
    from tb_detection.approaches.a5_ensemble.suite import (
        build_a5_summary,
        run_embedding_gbdt_ensemble,
        run_prediction_ensemble,
    )
    from tb_detection.core.tracking.registry import build_results_index

    try:
        raw = tomllib.loads(config.read_text(encoding="utf-8"))
        ens = raw.get("ensemble", raw)
        run_id = str(ens["run_id"])
        combiner = str(ens["combiner"])
        split_ref = Path(ens["split_ref_path"])
        results_root = Path(ens.get("results_root", "results"))
        if combiner == "E5_embedding_gbdt":
            caches = [Path(p) for p in ens["cache_paths"]]
            metrics = run_embedding_gbdt_ensemble(
                run_id, caches, split_ref, results_root
            )
        else:
            members = [Path(p) for p in ens["member_dirs"]]
            metrics = run_prediction_ensemble(
                run_id, combiner, members, split_ref, results_root
            )
        build_a5_summary(results_root)
        build_results_index(results_root)
        typer.echo(json.dumps(metrics, indent=2))
    except Exception as exc:
        _fail(exc, code=2)


@app.command("report")
def report_command(
    results_dir: Annotated[
        Path,
        typer.Option("--results-dir", help="Results root directory."),
    ] = Path("results"),
    out: Annotated[
        Path,
        typer.Option("--out", help="Output markdown report path."),
    ] = Path("docs/final_report.md"),
    readme: Annotated[
        Optional[Path],
        typer.Option("--readme", help="Optional README.md to update table."),
    ] = None,
) -> None:
    """Generate full Section 16.1 report from ``results_index.json``."""
    from tb_detection.core.eval.report_builder import (
        generate_final_report,
        update_readme_results,
    )
    from tb_detection.core.tracking.registry import build_results_index

    build_results_index(results_dir)
    generate_final_report(results_dir, out)
    if readme is not None:
        update_readme_results(results_dir, readme)
    typer.echo(f"Wrote report to {out}")


@dashboard_app.command("build")
def dashboard_build(
    results_dir: Annotated[
        Path,
        typer.Option("--results-dir", help="Results root directory."),
    ] = Path("results"),
    dashboard_dir: Annotated[
        Path,
        typer.Option("--dashboard-dir", help="Static dashboard folder."),
    ] = Path("dashboard"),
    export_html: Annotated[
        Path,
        typer.Option("--export-html", help="Single-file offline HTML export."),
    ] = Path("results/dashboard_export.html"),
) -> None:
    """Scan results/, regenerate ``results_index.json``, and export HTML."""
    from tb_detection.core.tracking.registry import (
        build_results_index,
        export_static_dashboard_html,
    )

    idx = build_results_index(results_dir)
    if (dashboard_dir / "index.html").is_file():
        export_static_dashboard_html(dashboard_dir, idx, export_html)
    typer.echo(
        f"Indexed {len(idx['runs'])} valid run(s), "
        f"{len(idx['errors'])} error(s)."
    )


@dashboard_app.command("serve")
def dashboard_serve(
    dashboard_dir: Annotated[
        Path,
        typer.Option("--dashboard-dir", help="Static dashboard directory."),
    ] = Path("dashboard"),
    results_dir: Annotated[
        Path,
        typer.Option("--results-dir", help="Results directory."),
    ] = Path("results"),
    port: Annotated[
        int,
        typer.Option("--port", help="HTTP port."),
    ] = 8501,
    host: Annotated[
        str,
        typer.Option("--host", help="Bind address."),
    ] = "127.0.0.1",
) -> None:
    """Build index and serve the offline static dashboard over HTTP."""
    from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

    from tb_detection.core.tracking.registry import build_results_index

    build_results_index(results_dir)

    class _Handler(SimpleHTTPRequestHandler):
        def translate_path(self, path: str) -> str:
            if path.startswith("/results/"):
                rel = path.removeprefix("/results/").split("?")[0]
                return str((results_dir.resolve() / rel))
            clean = path.split("?")[0].lstrip("/") or "index.html"
            return str((dashboard_dir.resolve() / clean))

    server = ThreadingHTTPServer((host, port), _Handler)
    typer.echo(f"Serving TB dashboard at http://{host}:{port}/")
    server.serve_forever()


@queue_app.command("submit")
def queue_submit(
    cmd: Annotated[
        list[str],
        typer.Argument(help="Command tokens to enqueue."),
    ],
    queue_dir: Annotated[
        Path,
        typer.Option("--queue-dir", help="Queue state directory."),
    ] = Path("results/.queue"),
) -> None:
    """Submit a job to the lock-directory queue."""
    from tb_detection.core.tracking.queue import JobQueue

    job = JobQueue(queue_dir=queue_dir).submit(cmd)
    typer.echo(json.dumps({"job_id": job.job_id, "status": job.status}))


@queue_app.command("status")
def queue_status(
    queue_dir: Annotated[
        Path,
        typer.Option("--queue-dir", help="Queue state directory."),
    ] = Path("results/.queue"),
) -> None:
    """Display queued and running jobs."""
    from tb_detection.core.tracking.queue import JobQueue

    jobs = JobQueue(queue_dir=queue_dir).status()
    typer.echo(json.dumps(jobs, indent=2))


@queue_app.command("cancel")
def queue_cancel(
    job_id: Annotated[str, typer.Argument(help="Job ID to cancel.")],
    queue_dir: Annotated[
        Path,
        typer.Option("--queue-dir", help="Queue state directory."),
    ] = Path("results/.queue"),
) -> None:
    """Cancel a queued/running job and free its lock slot."""
    from tb_detection.core.tracking.queue import JobQueue

    ok = JobQueue(queue_dir=queue_dir).cancel(job_id)
    if not ok:
        _fail(FileNotFoundError(f"Job not found: {job_id}"), code=1)
    typer.echo(f"Cancelled {job_id}")


def main() -> None:
    """Entry point for the ``tb`` console script."""
    app()


if __name__ == "__main__":
    main()
