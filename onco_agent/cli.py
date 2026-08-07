"""Command-line interface for Onco Agent.

    onco-agent train      [--modality breast|brain|all] [--brain-data DIR]
    onco-agent screen     breast --case 12 | --features case.json
    onco-agent screen     brain  --image slice.png
    onco-agent ask        "work up case 12"        # agentic
    onco-agent chat                                 # interactive agent
    onco-agent model-card [--modality ...]
    onco-agent demo                                 # end-to-end smoke run
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from onco_agent import DISCLAIMER, __version__
from onco_agent.config import PATHS
from onco_agent.ml import registry

BANNER = f"Onco Agent v{__version__}"


# --------------------------------------------------------------------------- #
# Rendering helpers
# --------------------------------------------------------------------------- #


def _print_prediction(prediction) -> None:
    label = "malignancy" if prediction.modality == "breast" else "tumour"
    print(f"\n  Probability of {label}: {prediction.probability:.3f}")
    print(f"  Triage band:            {prediction.band.upper()}")
    print(f"  Next step:              {prediction.recommendation}")
    if prediction.top_contributions:
        print("\n  Drivers:")
        for contribution in prediction.top_contributions:
            print(
                f"    {contribution.name:<28} value={contribution.value:>10.4g}  "
                f"z={contribution.z_score:>+6.2f}  push={contribution.contribution:>+6.2f}"
            )
    for caveat in prediction.caveats:
        print(f"\n  ! {caveat}")
    print()


def _print_card(card) -> None:
    payload = card.as_dict()
    print(f"\n  Modality:   {payload['modality']}")
    print(f"  Algorithm:  {payload['algorithm']}")
    print(f"  Trained:    {payload['trained_at']}")
    print(f"  Data:       {payload['training_data']}")
    print(f"  Samples:    {payload['n_samples']} ({payload['n_features']} features, "
          f"prevalence {payload['prevalence']:.3f})")
    print(f"  Serving:    {'YES' if payload['fit_to_serve'] else 'NO - below AUC floor'}")
    print("  Out-of-fold metrics:")
    for name, value in payload["metrics"].items():
        print(f"    {name:<14} {value:.4f}")
    print("  Limitations:")
    for limitation in payload["limitations"]:
        print(f"    - {limitation}")
    print()


# --------------------------------------------------------------------------- #
# Commands
# --------------------------------------------------------------------------- #


def cmd_train(args: argparse.Namespace) -> int:
    modality = args.modality
    if modality in ("breast", "all"):
        print("Training breast detector ...")
        detector = registry.get_breast_detector(retrain=True)
        print(f"  saved -> {PATHS.models / 'breast_detector.joblib'}")
        _print_card(detector.card)
    if modality in ("brain", "all"):
        source = args.brain_data or "synthetic phantoms (no --brain-data given)"
        print(f"Training brain detector from {source} ...")
        detector = registry.get_brain_detector(retrain=True, data_dir=args.brain_data)
        print(f"  saved -> {PATHS.models / 'brain_detector.joblib'}")
        _print_card(detector.card)
    return 0


def cmd_screen_breast(args: argparse.Namespace) -> int:
    detector = registry.get_breast_detector()

    if args.features:
        path = Path(args.features).expanduser()
        if not path.is_file():
            print(f"error: no such file: {path}", file=sys.stderr)
            return 2
        features = json.loads(path.read_text(encoding="utf-8"))
        source = str(path)
        truth = None
    else:
        index = 0 if args.case is None else args.case
        try:
            features = detector.reference_case(index)
            truth = detector.reference_label(index)
        except IndexError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        source = f"WDBC reference case {index}"

    try:
        prediction = detector.predict(features)
    except KeyError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print(f"\n{BANNER} - breast FNA screen ({source})")
    _print_prediction(prediction)
    if truth is not None:
        print(f"  Recorded ground truth: {'malignant' if truth else 'benign'}\n")
    if args.json:
        print(json.dumps(prediction.as_dict(), indent=2))
    return 0


def cmd_screen_brain(args: argparse.Namespace) -> int:
    path = Path(args.image).expanduser()
    if not path.is_file():
        print(f"error: no such image: {path}", file=sys.stderr)
        return 2

    detector = registry.get_brain_detector()
    prediction = detector.predict_image(path)
    print(f"\n{BANNER} - brain MRI screen ({path})")
    _print_prediction(prediction)
    if args.json:
        print(json.dumps(prediction.as_dict(), indent=2))
    return 0


def cmd_model_card(args: argparse.Namespace) -> int:
    if args.modality in ("breast", "all"):
        _print_card(registry.get_breast_detector().card)
    if args.modality in ("brain", "all"):
        _print_card(registry.get_brain_detector().card)
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    from onco_agent.agent.core import OncoAgent
    from onco_agent.reporting import report_from_run

    agent = OncoAgent(force_offline=args.offline)
    run = agent.run(args.prompt)

    print(f"\n{BANNER} - {run.mode} mode ({run.model})\n")
    for note in run.notes:
        print(f"  [note] {note}")
    if run.notes:
        print()
    if run.refused:
        print(f"  {run.refusal}\n")
    print(run.narrative)
    print()
    print(f"  {len(run.tool_calls)} tool call(s): "
          f"{', '.join(c.name for c in run.tool_calls) or 'none'}")
    if run.usage:
        print("  tokens: " + ", ".join(f"{k}={v}" for k, v in sorted(run.usage.items())))

    saved = [c for c in run.tool_calls if c.name == "save_case_report"]
    if args.report and not saved:
        path = report_from_run(run)
        print(f"  report -> {path}")
    elif saved:
        print(f"  report -> {json.loads(saved[-1].result).get('saved_to')}")
    print()
    return 1 if run.refused else 0


def cmd_chat(args: argparse.Namespace) -> int:
    from onco_agent.agent.core import OncoAgent

    agent = OncoAgent(force_offline=args.offline)
    print(f"\n{BANNER} - interactive. Ctrl-D or 'exit' to quit.")
    print(f"{DISCLAIMER}\n")
    while True:
        try:
            prompt = input("you > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not prompt:
            continue
        if prompt.lower() in {"exit", "quit"}:
            return 0
        run = agent.run(prompt)
        for note in run.notes:
            print(f"[note] {note}")
        print(f"\nonco-agent > {run.refusal or run.narrative}\n")


def cmd_demo(args: argparse.Namespace) -> int:
    """End-to-end smoke run: train, screen a known case of each modality, report."""
    import numpy as np

    from onco_agent.data.brain import make_phantom
    from onco_agent.data.breast import load_dataset
    from onco_agent.reporting import write_report

    print(f"\n{BANNER} - demo\n{DISCLAIMER}\n")

    breast = registry.get_breast_detector()
    dataset = load_dataset()
    malignant = int(np.argmax(dataset.y))
    benign = int(np.argmin(dataset.y))
    lines: list[str] = ["## Breast FNA screen"]
    for index in (malignant, benign):
        prediction = breast.predict(breast.reference_case(index))
        truth = "malignant" if breast.reference_label(index) else "benign"
        print(f"WDBC case {index} (ground truth: {truth})")
        _print_prediction(prediction)
        lines.append(
            f"- Case {index} (truth: {truth}): p={prediction.probability:.3f} "
            f"-> {prediction.band}"
        )

    brain = registry.get_brain_detector()
    directory = PATHS.ensure().datasets / "demo_slices"
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(11)
    lines.append("\n## Brain MRI screen")
    for tumour in (True, False):
        from PIL import Image

        phantom = make_phantom(rng, tumour=tumour)
        path = directory / f"phantom_{'tumour' if tumour else 'normal'}.png"
        Image.fromarray((phantom * 255).astype("uint8")).save(path)
        prediction = brain.predict_image(path)
        print(f"{path.name} (phantom label: {'tumour' if tumour else 'normal'})")
        _print_prediction(prediction)
        lines.append(
            f"- {path.name} (phantom label: {'tumour' if tumour else 'normal'}): "
            f"p={prediction.probability:.3f} -> {prediction.band}"
        )

    path = write_report(
        title="Onco Agent demo run",
        body="\n".join(lines),
        notes=[
            "Demo output. Breast cases are real WDBC records; MRI slices are "
            "synthetic phantoms with no clinical meaning."
        ],
    )
    print(f"Report written to {path}\n")
    return 0


# --------------------------------------------------------------------------- #
# Parser
# --------------------------------------------------------------------------- #


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="onco-agent",
        description=f"{BANNER} - agentic screening support for breast cancer and "
        "brain tumour detection. " + DISCLAIMER,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=BANNER)
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    sub = parser.add_subparsers(dest="command", required=True)

    train = sub.add_parser("train", help="train and persist the detectors")
    train.add_argument("--modality", choices=("breast", "brain", "all"), default="all")
    train.add_argument(
        "--brain-data",
        help="directory of MRI slices laid out as <root>/{tumor,no_tumor}/*.png. "
        "Omit to train on synthetic phantoms.",
    )
    train.set_defaults(func=cmd_train)

    screen = sub.add_parser("screen", help="run a detector directly")
    screen_sub = screen.add_subparsers(dest="modality", required=True)

    screen_breast = screen_sub.add_parser("breast", help="score an FNA case")
    group = screen_breast.add_mutually_exclusive_group()
    group.add_argument("--case", type=int, help="WDBC reference case index (0-568)")
    group.add_argument("--features", help="JSON file of the 30 WDBC features")
    screen_breast.add_argument("--json", action="store_true", help="also print raw JSON")
    screen_breast.set_defaults(func=cmd_screen_breast)

    screen_brain = screen_sub.add_parser("brain", help="score an MRI slice")
    screen_brain.add_argument("--image", required=True, help="path to an MRI slice")
    screen_brain.add_argument("--json", action="store_true", help="also print raw JSON")
    screen_brain.set_defaults(func=cmd_screen_brain)

    card = sub.add_parser("model-card", help="show detector provenance and metrics")
    card.add_argument("--modality", choices=("breast", "brain", "all"), default="all")
    card.set_defaults(func=cmd_model_card)

    ask = sub.add_parser("ask", help="run an agentic workup from a natural-language prompt")
    ask.add_argument("prompt")
    ask.add_argument("--offline", action="store_true", help="force the deterministic planner")
    ask.add_argument(
        "--no-report",
        dest="report",
        action="store_false",
        help="do not write a case report",
    )
    ask.set_defaults(func=cmd_ask, report=True)

    chat = sub.add_parser("chat", help="interactive agent session")
    chat.add_argument("--offline", action="store_true", help="force the deterministic planner")
    chat.set_defaults(func=cmd_chat)

    demo = sub.add_parser("demo", help="end-to-end demonstration run")
    demo.set_defaults(func=cmd_demo)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    return int(args.func(args) or 0)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
