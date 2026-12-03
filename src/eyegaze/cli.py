"""``eyegaze`` command line. Run ``uv run eyegaze --help``."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import Annotated

import typer
from typer.core import TyperGroup

from eyegaze.config import get_paths

# Windows consoles default to cp1252, which cannot encode characters such as "→"; printing one
# crashed `eyegaze annotate` after it had finished. Replace them instead of failing.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(errors="replace")

# `eyegaze --help` lists the commands in pipeline order, one panel per stage.
SETUP, COLLECTION, CHECKS, TRAINING, EVALUATION, TUNING = (
    "0 Setup", "1 Data collection", "2 Checks and audits", "3 Training", "4 Testing and evaluation", "5 Tuning")


class _StageOrder(TyperGroup):
    """Commands sorted by stage panel; within a stage, in the order they are defined here."""

    def list_commands(self, ctx: typer.Context) -> list[str]:
        names = super().list_commands(ctx)
        return sorted(names, key=lambda n: getattr(self.commands[n], "rich_help_panel", None) or "")


app = typer.Typer(help="Point-of-gaze dataset recorder and evaluation pipeline.\n\n"
                       "Run `eyegaze` with no command to open the app (Record, View, Results) at "
                       "http://localhost:8765.", cls=_StageOrder)
export_app = typer.Typer(help="Package sessions for sharing.", no_args_is_help=True)
app.add_typer(export_app, name="export", rich_help_panel=COLLECTION)

DataDir = Annotated[Path | None, typer.Option("--data-dir", help="Override the data folder")]
SessionArgs = Annotated[list[Path], typer.Argument(help="Session folders, or folders of sessions (e.g. data/raw)")]


@app.command(rich_help_panel=SETUP)
def doctor(data_dir: DataDir = None) -> None:
    """Check this machine: OS, hardware, accelerators, browser, packages, disk, assets."""
    from eyegaze.collect.assets import missing_assets
    from eyegaze.hardware import platform_info

    paths = get_paths(data_dir)
    info = platform_info()
    typer.echo(f"OS          {info.os} {info.os_version} ({info.arch})")
    typer.echo(f"CPU         {info.cpu}   RAM {info.ram_gb} GB")
    typer.echo(f"Python      {info.python}")
    typer.echo(f"torch       {info.torch or 'not installed (uv sync --extra train)'}  → device '{info.torch_device}'")
    for acc in info.accelerators:
        typer.echo(f"            {acc}")
    typer.echo(f"Browser     {info.chrome or 'Chrome/Edge not found — install Google Chrome for recording'}")
    for pkg, ver in info.packages.items():
        typer.echo(f"  {pkg:<22}{ver}")
    paths.ensure()
    free = shutil.disk_usage(paths.data).free / 1e9
    typer.echo(f"Data folder {paths.data}  ({free:.0f} GB free; a 1-minute 1080p session is ~0.4–0.7 GB)")
    missing = missing_assets(paths.cache)
    typer.echo("MediaPipe   " + ("cached" if not missing else f"{len(missing)} files not cached — run `eyegaze fetch-assets`"))


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    host: str = typer.Option("127.0.0.1", help="Keep 127.0.0.1: browsers only allow the camera on localhost or HTTPS"),
    port: int = 8765,
    open_browser: bool = typer.Option(True, "--open/--no-open"),
    data_dir: DataDir = None,
) -> None:
    """With no command: start the app, home page with Record, View and Results."""
    if ctx.invoked_subcommand is not None:
        return
    from eyegaze.collect.server import serve

    serve(get_paths(data_dir), host=host, port=port, open_browser=open_browser)


@app.command(rich_help_panel=COLLECTION)
def view(
    folders: Annotated[list[Path] | None, typer.Argument(help="Folders to look for sessions in (default: data/raw)")] = None,
    port: int = 8766,
    session: str | None = typer.Option(None, help="Open this session id directly"),
    open_browser: bool = typer.Option(True, "--open/--no-open"),
    data_dir: DataDir = None,
) -> None:
    """Read-only viewer on its own (no recording), e.g. for other folders or teammates.

    The same viewer is already in the app (`uv run eyegaze`, View on the home page).
    """
    from eyegaze.viewer.api import serve_viewer

    paths = get_paths(data_dir).ensure()
    serve_viewer(paths, [Path(f).resolve() for f in folders] if folders else [paths.raw],
                 port=port, open_browser=open_browser, session=session)


@app.command("fetch-assets", rich_help_panel=SETUP)
def fetch_assets(data_dir: DataDir = None) -> None:
    """Download the pinned MediaPipe browser bundle and face model for offline use."""
    from eyegaze.collect.assets import fetch_all

    paths = get_paths(data_dir).ensure()
    for p in fetch_all(paths.cache):
        typer.echo(f"  {p.stat().st_size / 1e6:6.1f} MB  {p.relative_to(paths.cache)}")


@app.command(rich_help_panel=COLLECTION)
def protocols(
    name: Annotated[str | None, typer.Argument(help="Show one protocol's compiled schedule")] = None,
    width: float = 1512, height: float = 982, px_per_mm: float = 5.0, seed: int = 0,
    data_dir: DataDir = None,
) -> None:
    """List recording protocols, or show one compiled for a screen."""
    from eyegaze.collect.protocol import (
        ScreenGeom,
        compile_protocol,
        list_protocols,
        load_protocol,
        summarize,
    )

    paths = get_paths(data_dir)
    if name is None:
        for p in list_protocols(paths.user_protocols).values():
            s = summarize(p)
            typer.echo(f"{s['name']:<18} {s['profile']:<6} ~{s['estimated_minutes']} min  {s['description'][:70]}")
        return
    sched = compile_protocol(load_protocol(name, paths.user_protocols),
                             ScreenGeom(width_css=width, height_css=height, px_per_mm=px_per_mm), seed)
    for b in sched["blocks"]:
        typer.echo(f"[{b['index']:>2}] {b['name']:<20} {b['type']:<12} {len(b['trials']):>3} trials  {b['duration_ms'] / 1000:6.1f} s")
    typer.echo(f"estimated total: {sched['estimated_duration_ms'] / 60000:.1f} min (screen {width:.0f}x{height:.0f} CSS px)")


@app.command(rich_help_panel=CHECKS)
def validate(sessions: SessionArgs, as_json: bool = typer.Option(False, "--json")) -> None:
    """Check session folders against the data contract (exit code 1 on any error)."""
    from eyegaze.checks.validate import find_sessions, validate_session

    found = find_sessions(sessions)
    if not found:
        typer.echo("No session folders found.", err=True)
        raise typer.Exit(2)
    reports = [validate_session(s, write=True) for s in found]
    if as_json:
        typer.echo(json.dumps([r.to_dict() for r in reports], indent=2))
    else:
        for r in reports:
            typer.echo(r.format())
    raise typer.Exit(0 if all(r.ok for r in reports) else 1)


@app.command(rich_help_panel=COLLECTION)
def recover(session: Path) -> None:
    """Finish a session left open by a crash (computes stats, marks it aborted)."""
    from eyegaze.checks.validate import validate_session
    from eyegaze.collect.writer import finalize_session

    meta = finalize_session(session, "aborted")
    typer.echo(f"{meta.session_id}: {meta.stats.n_frames} frames recovered")
    typer.echo(validate_session(session, write=True).format())


@app.command(rich_help_panel=COLLECTION)
def annotate(
    sessions: SessionArgs,
    crops: bool = typer.Option(True, "--crops/--no-crops", help="Write normalized face/eye crops"),
    force: bool = typer.Option(False, help="Redo sessions that are already annotated"),
    display_latency: str = typer.Option("auto", help="'auto' (from the sync flash) or milliseconds"),
    data_dir: DataDir = None,
) -> None:
    """Landmarks, head pose, blinks, gaze labels and normalized crops for each session."""
    from eyegaze.checks.validate import find_sessions
    from eyegaze.collect.assets import face_model_path
    from eyegaze.preprocess.annotate import annotate_session, annotation_summary

    paths = get_paths(data_dir).ensure()
    model = face_model_path(paths.cache)
    latency: float | str = display_latency if display_latency == "auto" else float(display_latency)
    for s in find_sessions(sessions):
        typer.echo(f"{s.name}")
        out = annotate_session(
            s, paths.derived, model, crops=crops, force=force, display_latency_ms=latency,
            progress=lambda i, n: typer.echo(f"  {i}/{n} frames", nl=True),
        )
        summary = annotation_summary(out)
        typer.echo(f"  faces {summary['faces_found']}/{summary['frames']}, valid labels "
                   f"{summary['valid_labels_with_face']} (with face) → {out}")


@app.command(rich_help_panel=COLLECTION)
def blazegaze(
    sessions: SessionArgs,
    force: bool = typer.Option(False, help="Redo sessions that already have BlazeGaze features"),
    device: str = typer.Option("", help="torch device (default: cuda > mps > cpu)"),
    data_dir: DataDir = None,
) -> None:
    """BlazeGaze eye embeddings for each session (WebEyeTrack's pretrained model; needs
    `uv sync --extra train`). The `blazegaze` model then scores without torch."""
    try:
        import torch  # noqa: F401
    except ImportError:
        typer.echo("BlazeGaze needs PyTorch: uv sync --extra train", err=True)
        raise typer.Exit(1) from None
    from eyegaze.checks.validate import find_sessions
    from eyegaze.collect.assets import blazegaze_model_path, face_model_path
    from eyegaze.models.blazegaze.features import extract_session, load_features

    paths = get_paths(data_dir).ensure()
    model_json, face = blazegaze_model_path(paths.cache), face_model_path(paths.cache)
    for s in find_sessions(sessions):
        typer.echo(f"{s.name}")
        try:
            out = extract_session(s, paths.derived, model_json, face, device=device or None, force=force,
                                  progress=lambda i, n: typer.echo(f"  {i}/{n}", nl=True))
        except ValueError as exc:
            typer.echo(f"  skipped: {exc}")
            continue
        m = load_features(out.parent)["manifest"]
        typer.echo(f"  inputs for {m['frames_ok']}/{m['frames']} frames on {m['device']} → {out}")


@export_app.command("kaggle")
def export_kaggle_cmd(
    sessions: SessionArgs,
    out: Annotated[Path, typer.Option(help="New, empty output folder")],
    owner: Annotated[str, typer.Option(help="Your Kaggle username")],
    slug: Annotated[str, typer.Option(help="Dataset slug, e.g. webcam-gaze-cs5330")],
    title: str = "Webcam Point-of-Gaze Dataset",
    visibility: str = typer.Option("private", help="private | public"),
    include_frames: bool = typer.Option(False, help="Also copy full camera frames (large)"),
    crops: bool = typer.Option(True, "--crops/--no-crops"),
    confirm_public: bool = typer.Option(False, help="Required for a public export"),
    data_dir: DataDir = None,
) -> None:
    """Build a Kaggle dataset folder (consent-filtered). Does not upload anything."""
    from eyegaze.checks.validate import find_sessions
    from eyegaze.export.kaggle import export_kaggle

    if visibility not in ("private", "public"):
        raise typer.BadParameter("visibility must be private or public")
    paths = get_paths(data_dir)
    report = export_kaggle(
        find_sessions(sessions), paths.derived, out, owner=owner, slug=slug, title=title,
        visibility=visibility, include_frames=include_frames, include_crops=crops,  # type: ignore[arg-type]
        confirm_public=confirm_public,
    )
    typer.echo(report.format())
    flag = " --public" if visibility == "public" else ""
    typer.echo("\nTo upload (needs the kaggle CLI and ~/.kaggle/kaggle.json):")
    typer.echo(f"  first time:  kaggle datasets create -p \"{out}\" --dir-mode zip{flag}")
    typer.echo(f"  new version: kaggle datasets version -p \"{out}\" --dir-mode zip -m \"describe the change\"")


@app.command("calibrate-camera", rich_help_panel=SETUP)
def calibrate_camera(
    images: Path,
    pattern: str = typer.Option("9x6", help="Inner corners, columns x rows"),
    square_mm: float = typer.Option(25.0, help="Printed square size"),
    device: str | None = typer.Option(None, help="Save the result into this device profile"),
    data_dir: DataDir = None,
) -> None:
    """Checkerboard calibration from a folder of photos."""
    from eyegaze.collect.devices import load_profile, save_profile
    from eyegaze.geometry.camera import calibrate_checkerboard

    cols, rows = (int(x) for x in pattern.lower().split("x"))
    k, used = calibrate_checkerboard(sorted(images.glob("*.jpg")) + sorted(images.glob("*.png")), (cols, rows), square_mm)
    typer.echo(json.dumps(k.model_dump(), indent=2))
    typer.echo(f"{len(used)} photos used, reprojection error {k.rms_px:.3f} px")
    if device:
        paths = get_paths(data_dir).ensure()
        profile = load_profile(paths.devices, device)
        profile.intrinsics[f"{k.width}x{k.height}"] = k
        save_profile(paths.devices, profile)
        typer.echo(f"saved to device profile {device}")


@app.command(rich_help_panel=COLLECTION)
def simulate(
    out: Path,
    protocol: str = "quick_check",
    participants: int = typer.Option(1, help="Number of simulated participants"),
    seed: int = 0,
) -> None:
    """Write simulated sessions that follow the data contract (for testing the pipeline)."""
    from eyegaze.collect.simulate import simulate_session

    for i in range(participants):
        root = simulate_session(out, protocol, seed=seed + i, participant_id=f"SIM{i + 1:02d}")
        typer.echo(root)


@app.command("make-example", rich_help_panel=COLLECTION)
def make_example(out: Path = Path("examples")) -> None:
    """Regenerate examples/session_example (tiny simulated session in the contract format)."""
    from eyegaze.collect.simulate import simulate_session

    target = out / "session_example"
    if target.exists():
        shutil.rmtree(target)
    root = simulate_session(out, "quick_check", seed=7, participant_id="EXAMPLE",
                            camera_size=(160, 120), fps=12.0, session_id="session_example")
    typer.echo(f"wrote {root}")


def _g(v: object) -> str:
    return f"{v:.3g}" if isinstance(v, float) else str(v)


@app.command(rich_help_panel=EVALUATION)
def evaluate(
    inputs: Annotated[list[Path], typer.Argument(help="An experiment YAML, or session folders / folders of sessions")],
    out: Path | None = typer.Option(None, help="Run folder (default runs/<experiment name>)"),
    settings: Path | None = typer.Option(None, help="Measurement settings YAML (when given session folders)"),
    cache: bool = typer.Option(True, "--cache/--no-cache", help="Reuse cached model predictions"),
    data_dir: DataDir = None,
) -> None:
    """Run the pipeline: validate, reference, predict, measure, compare, report (runs/<name>/)."""
    from eyegaze.evaluation.runner import Experiment, load_experiment, run_experiment

    paths = get_paths(data_dir)
    if len(inputs) == 1 and inputs[0].suffix in (".yaml", ".yml"):
        exp = load_experiment(inputs[0], paths.repo)
        if exp.tune:
            typer.echo(f"{inputs[0].name} is a tuning experiment: run `eyegaze tune {inputs[0]}` instead "
                       "(evaluate would score the locked test participants too)", err=True)
            raise typer.Exit(2)
    else:
        exp = Experiment(name="evaluate", sessions=[p.resolve() for p in inputs],
                         settings=settings or paths.repo / "configs" / "metrics" / "demonstration.yaml")
    run = run_experiment(exp, paths, out, use_cache=cache)
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    for r in summary["sessions"]:
        typer.echo(f"{r['status']:<9} {r['session']}")
    for name, s in summary["spatial"].items():
        typer.echo(f"spatial   {name}: median error {_g(s.get('error_deg_median_median_over_sessions'))} deg, "
                   f"data loss {_g(s.get('data_loss_median_over_sessions'))} over {s['sessions']} session(s)")
    for s in summary["behavioural"]:
        typer.echo(f"behaviour {s['prediction']} {s['metric']}: {s['compared']}/{s['trials']} compared, "
                   f"bias {_g(s['bias'])}")
    for w in summary["warnings"]:
        typer.echo(f"warning   {w}")
    typer.echo(f"report    {run / 'report.md'}")


@app.command(rich_help_panel=TUNING)
def tune(
    experiment: Path,
    out: Path | None = typer.Option(None, help="Tuning folder (default runs/<experiment name>-tuning)"),
    cache: bool = typer.Option(True, "--cache/--no-cache", help="Reuse cached model predictions"),
    data_dir: DataDir = None,
) -> None:
    """Try prediction settings on the dev participants, rank them by one metric, and write
    best.yaml to score the winner once on the locked test participants."""
    from eyegaze.evaluation.runner import load_experiment
    from eyegaze.tuning.tune import run_tuning

    paths = get_paths(data_dir)
    exp = load_experiment(experiment, paths.repo)
    if not exp.tune:
        raise typer.BadParameter(f"{experiment.name} has no `tune:` block (example: "
                                 "configs/experiments/tune_blazegaze.yaml)")
    try:
        res = run_tuning(exp, paths, out, use_cache=cache)
    except ValueError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(2) from None
    typer.echo(f"dev       {', '.join(res['dev_participants'])}")
    typer.echo(f"test      {', '.join(res['test_participants'])} (locked: not evaluated here)")
    for r in res["ranking"]:
        score = _g(r["value"]) if r["value"] is not None else f"- ({r['reason']})"
        place = f"#{r['rank']}" if r["rank"] else "-"
        typer.echo(f"{place:>4}  {res['objective']} {score}  {r['candidate']}")
    typer.echo(f"report    {res['run'] / 'report.md'}")
    if res["best_yaml"] is None:
        typer.echo("no candidate could be scored on the dev sessions; see tuning.csv", err=True)
        raise typer.Exit(1)
    final, repo = Path(res["best_yaml"]).resolve(), paths.repo.resolve()
    shown = final.relative_to(repo).as_posix() if final.is_relative_to(repo) else str(final)
    typer.echo(f"best      {res['best']}")
    typer.echo(f"final     uv run eyegaze evaluate {shown!r}   (once, at the end)" if " " in shown
               else f"final     uv run eyegaze evaluate {shown}   (once, at the end)")


@app.command(rich_help_panel=TRAINING)
def train(
    experiment: Path,
    participants: str = typer.Option(..., help="Comma-separated ids of the training participants"),
    out: Path | None = typer.Option(None, help="Artifact path (default runs/models/<experiment>-population.json)"),
    ridge: float = 1.0,
    data_dir: DataDir = None,
) -> None:
    """Optional training: fit the population baseline on the training participants only."""
    from eyegaze.checks.validate import find_sessions, validate_session
    from eyegaze.data.derived import load_derived
    from eyegaze.data.sessions import load_session
    from eyegaze.evaluation.runner import load_experiment
    from eyegaze.models.base import SessionInputs
    from eyegaze.training.train import save_artifact, train_landmark_ridge

    paths = get_paths(data_dir)
    exp = load_experiment(experiment, paths.repo)
    inputs = []
    for root in find_sessions(exp.sessions):
        report = validate_session(root, write=False)
        if not report.ok:  # the same rule as `evaluate`: a malformed session never enters a model
            typer.echo(f"skipped   {root.name}: {'; '.join(report.errors)}")
            continue
        s = load_session(root)
        inputs.append(SessionInputs(session=s, derived=load_derived(paths.derived, s.session_id)))
    people = [p.strip() for p in participants.split(",") if p.strip()]
    art = train_landmark_ridge(inputs, people, ridge)
    target = out or paths.repo / "runs" / "models" / f"{exp.name}-population.json"
    save_artifact(target, art)
    typer.echo(f"trained on {', '.join(art['trained_on'])} ({art['frames']} frames, "
               f"{len(art['sessions'])} sessions) -> {target}")
    typer.echo(f"use it with:  - {{model: landmark_ridge, artifact: {target}}}")


@app.command("metrics-example", rich_help_panel=EVALUATION)
def metrics_example(out: Path | None = typer.Option(None, help="Run folder (default runs/metrics_example)")) -> None:
    """Run the worked example and check it against the hand-calculated answers."""
    from eyegaze.evaluation.runner import load_experiment, run_experiment
    from eyegaze.evaluation.worked_example import check_run

    paths = get_paths()
    folder = paths.repo / "examples" / "metrics_example"
    run = run_experiment(load_experiment(folder / "experiment.yaml", paths.repo), paths, out, use_cache=False)
    failures = check_run(run, folder / "expected.json")
    for f in failures:
        typer.echo(f"  MISMATCH {f}")
    typer.echo(f"{'PASS' if not failures else 'FAIL'}  worked example ({run / 'report.md'})")
    raise typer.Exit(0 if not failures else 1)


if __name__ == "__main__":
    app()
