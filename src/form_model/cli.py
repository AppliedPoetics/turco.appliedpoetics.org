"""Command-line interface for analysis and M0 evaluation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from form_model import __version__
from form_model.analyzer import FormAnalyzer
from form_model.annotations import AnnotationBundle, evaluate_annotation_bundle
from form_model.evaluation import evaluate_chicago, evaluate_haider
from form_model.m2 import DEFAULT_REVIEW_PATH


def _rhyme_types(value: str | None) -> tuple[str, ...]:
    if value is None:
        return ("perfect", "slant")
    return tuple(part.strip() for part in value.split(",") if part.strip())


def _add_rhyme_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--rhyme-types",
        default="perfect,slant",
        help="Accepted relations: comma-separated perfect, slant, assonance",
    )
    parser.add_argument(
        "--rhyme-grouping",
        choices=("complete", "hybrid", "transitive"),
        default="hybrid",
        help="Require direct links within groups, or use baseline transitive closure",
    )
    parser.add_argument(
        "--rhyme-merge-min-support",
        type=float,
        default=1.0,
        help="Required cross-group evidence for hybrid weak merges (default: 1.0)",
    )
    parser.add_argument(
        "--slant-nucleus-max",
        type=float,
        default=0.5,
        help="Maximum nucleus distance for slant rhymes (default: 0.5)",
    )
    parser.add_argument(
        "--no-slant-nucleus-cap",
        action="store_true",
        help="Reproduce the baseline's uncapped slant-nucleus behavior",
    )
    parser.add_argument(
        "--no-repetition",
        action="store_true",
        help="Do not treat repeated end words as repetition evidence",
    )


def _add_meter_options(parser: argparse.ArgumentParser) -> None:
    meter_group = parser.add_mutually_exclusive_group()
    meter_group.add_argument(
        "--poem-meter",
        dest="poem_meter",
        action="store_true",
        default=False,
        help="Opt into poem-consensus meter selection",
    )
    meter_group.add_argument(
        "--no-poem-meter",
        dest="poem_meter",
        action="store_false",
        help="Select each line's meter independently (default)",
    )
    parser.add_argument(
        "--poem-meter-max-delta",
        type=float,
        default=1.0,
        help="Maximum score penalty for a poem-consensus override (default: 1.0)",
    )
    parser.add_argument(
        "--max-alternatives",
        type=int,
        default=32,
        help="Maximum diverse meter alternatives per line (default: 32)",
    )


def _form_names(value: str | None) -> tuple[str, ...]:
    if not value:
        return ()
    if value == "all":
        from form_model.form_specs import NAMED_SPECS

        return tuple(NAMED_SPECS)
    return tuple(part.strip() for part in value.split(",") if part.strip())


def _analyzer(args: argparse.Namespace) -> FormAnalyzer:
    return FormAnalyzer(
        rhyme_types=_rhyme_types(getattr(args, "rhyme_types", None)),
        max_alternatives=getattr(args, "max_alternatives", 32),
        include_repetition=not getattr(args, "no_repetition", False),
        slant_nucleus_max=(
            None
            if getattr(args, "no_slant_nucleus_cap", False)
            else getattr(args, "slant_nucleus_max", 0.5)
        ),
        rhyme_grouping=getattr(args, "rhyme_grouping", "hybrid"),
        rhyme_merge_min_support=getattr(args, "rhyme_merge_min_support", 1.0),
        poem_meter=getattr(args, "poem_meter", False),
        poem_meter_max_delta=getattr(args, "poem_meter_max_delta", 1.0),
        poem_structure=not getattr(args, "no_poem_structure", False),
        named_forms=_form_names(getattr(args, "forms", None)),
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="form-analyzer")
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )
    commands = parser.add_subparsers(dest="command", required=True)

    analyze = commands.add_parser(
        "analyze", help="Write a JSON form record for one plain-text poem"
    )
    analyze.add_argument("input", help="Poem path, or - for standard input")
    analyze.add_argument(
        "--output", "-o", default="-", help="JSON destination, or - for stdout"
    )
    analyze.add_argument(
        "--no-meter", action="store_true", help="Skip metrical parsing"
    )
    analyze.add_argument("--no-rhyme", action="store_true", help="Skip rhyme detection")
    analyze.add_argument(
        "--forms",
        help=(
            "Comma-separated whole-form checks, or all: "
            "villanelle,pantoum,sestina,shakespearean_sonnet"
        ),
    )
    analyze.add_argument(
        "--no-poem-structure",
        action="store_true",
        help="Skip global rhyme, repetition, and other poem-wide structure",
    )
    _add_rhyme_options(analyze)
    _add_meter_options(analyze)

    realize = commands.add_parser(
        "realize", help="Realize a generative form and optional near-misses"
    )
    realize.add_argument("form", help="Built-in form name or generative JSON spec path")
    realize.add_argument("--seed", type=int, default=0)
    realize.add_argument("--near-misses", action="store_true")
    realize.add_argument("--analyze", action="store_true")
    realize.add_argument("--output", "-o", default="-")

    m1_gate = commands.add_parser("m1-gate", help="Run the M1 realizer gate")
    m1_gate.add_argument("--output-dir", default="reports/m1")
    m1_gate.add_argument("--seeds", default="0,1,2")

    m2_generate = commands.add_parser(
        "m2-generate", help="Generate typed questions for one realized form"
    )
    m2_generate.add_argument("form", help="Built-in form name")
    m2_generate.add_argument("--seed", type=int, default=0)
    m2_generate.add_argument("--near-misses", action="store_true")
    m2_generate.add_argument("--output", "-o", default="-")

    m2_gate = commands.add_parser("m2-gate", help="Run the M2 question/baseline gate")
    m2_gate.add_argument("--output-dir", default="reports/m2")
    m2_gate.add_argument("--seeds", default="0")
    m2_gate.add_argument("--review-path", default=str(DEFAULT_REVIEW_PATH))
    m2_gate.add_argument("--decisions", help="Optional M2.5 decision log path")
    m2_gate.add_argument("--llm", action="store_true")

    m3_smoke = commands.add_parser(
        "m3-smoke", help="Run a tiny DeBERTa M3 training job"
    )
    m3_smoke.add_argument("--output-dir", default="checkpoints/m3-smoke")
    m3_smoke.add_argument("--device", default="auto")

    m3_train = commands.add_parser("m3-train", help="Train M3 from a JSON config")
    m3_train.add_argument("config")

    m4_ingest = commands.add_parser(
        "m4-ingest", help="Ingest a local rights-reviewed PoeTree.en archive"
    )
    m4_ingest.add_argument("archive", help="Local en.zip; no download is performed")
    m4_ingest.add_argument("--config", default="configs/poetree-en.json")
    m4_ingest.add_argument("--rights", required=True, help="Rights-review manifest")
    m4_ingest.add_argument("--output-dir", default="data/sources/poetree-m4")
    m4_ingest.add_argument("--limit", type=int, help="Maximum accepted poems")

    m4_prepare = commands.add_parser(
        "m4-prepare", help="Analyze accepted PoeTree poems into objective questions"
    )
    m4_prepare.add_argument("accepted", help="Validated accepted.jsonl path")
    m4_prepare.add_argument("--output-dir", default="data/sources/poetree-m4")
    m4_prepare.add_argument("--max-poems", type=int)

    m4_train = commands.add_parser(
        "m4-train", help="Fine-tune and evaluate on licensed real poems"
    )
    m4_train.add_argument("config")

    m5_propose = commands.add_parser(
        "m5-propose", help="Propose feasible, diverse form specifications"
    )
    m5_propose.add_argument("config")

    m5_model_propose = commands.add_parser(
        "m5-model-propose", help="Score diverse form specifications with M4"
    )
    m5_model_propose.add_argument("config")

    review = commands.add_parser("review", help="M2.5 local human reviewer")
    review_commands = review.add_subparsers(dest="review_command", required=True)
    review_serve = review_commands.add_parser("serve")
    review_serve.add_argument("--host", default="127.0.0.1")
    review_serve.add_argument("--port", type=int, default=8765)
    review_serve.add_argument("--review-file", default=str(DEFAULT_REVIEW_PATH))
    review_serve.add_argument("--decisions")
    review_serve.add_argument("--blind", action="store_true")
    review_serve.add_argument("--reviewer", default="Doug")
    review_serve.add_argument(
        "--reviewer-options",
        help="Comma-separated reviewer dropdown names (default: Doug)",
    )
    review_serve.add_argument("--open-browser", action="store_true")

    review_refresh = review_commands.add_parser("refresh")
    review_refresh.add_argument("--review-file", default=str(DEFAULT_REVIEW_PATH))
    review_refresh.add_argument("--decisions")
    review_refresh.add_argument("--output-dir", default="data/reviews/m2-v1")
    review_refresh.add_argument("--archive-name", default="archive-v0")
    review_refresh.add_argument("--seeds", default="0")
    review_refresh.add_argument("--reason", required=True)

    annotations = commands.add_parser(
        "evaluate-annotations",
        help="Evaluate a versioned future-annotation bundle",
    )
    annotations.add_argument("data_dir")
    annotations.add_argument("--output-dir", default="reports/annotations/v0")

    haider = commands.add_parser(
        "evaluate-haider", help="Measure agreement with Haider EPG64"
    )
    haider.add_argument(
        "data_dir", help="Haider repository, SmallGold, or meter directory"
    )
    haider.add_argument("--output-dir", default="reports/m0/haider")
    haider.add_argument("--limit", type=int, help="Evaluate at most this many poems")
    haider.add_argument(
        "--split",
        choices=("all", "development", "validation"),
        default="all",
        help="Deterministic poem-level subset",
    )
    _add_meter_options(haider)

    chicago = commands.add_parser(
        "evaluate-chicago", help="Measure agreement with Chicago English gold"
    )
    chicago.add_argument("data_dir", help="Chicago repository or english_raw directory")
    chicago.add_argument("--output-dir", default="reports/m0/chicago")
    chicago.add_argument("--limit", type=int, help="Evaluate at most this many stanzas")
    chicago.add_argument(
        "--authors", help="Comma-separated raw-file basenames, such as wyatt,pope"
    )
    chicago.add_argument(
        "--split",
        choices=("all", "development", "validation"),
        default="all",
        help="Deterministic poem-level subset",
    )
    _add_rhyme_options(chicago)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "analyze":
            text = (
                sys.stdin.read()
                if args.input == "-"
                else Path(args.input).read_text(encoding="utf-8")
            )
            record = _analyzer(args).analyze(
                text,
                source={} if args.input == "-" else {"path": args.input},
                meter=not args.no_meter,
                rhyme=not args.no_rhyme,
            )
            serialized = (
                json.dumps(
                    record.to_dict(), indent=2, ensure_ascii=False, allow_nan=False
                )
                + "\n"
            )
            if args.output == "-":
                sys.stdout.write(serialized)
            else:
                Path(args.output).write_text(serialized, encoding="utf-8")
            return 0

        if args.command == "review":
            if args.review_command == "refresh":
                from form_model.reviews import refresh_review_sample

                summary = refresh_review_sample(
                    args.review_file,
                    args.decisions
                    or Path(args.review_file).with_name("decisions.jsonl"),
                    args.output_dir,
                    seeds=tuple(int(value) for value in args.seeds.split(",")),
                    reason=args.reason,
                    archive_name=args.archive_name,
                )
                json.dump(summary, sys.stdout, indent=2, ensure_ascii=False)
                sys.stdout.write("\n")
                return 0
            if args.host not in {"127.0.0.1", "localhost", "::1"}:
                raise ValueError(
                    "M2.5 is local-only; use an SSH tunnel instead of a remote host"
                )
            import uvicorn

            from form_model.review_app import create_app
            from form_model.reviews import ReviewStore

            decision_path = (
                Path(args.decisions)
                if args.decisions
                else Path(args.review_file).with_name("decisions.jsonl")
            )
            store = ReviewStore(Path(args.review_file), decision_path)
            reviewer_options = (
                tuple(
                    name.strip()
                    for name in args.reviewer_options.split(",")
                    if name.strip()
                )
                if args.reviewer_options
                else None
            )
            app = create_app(
                store,
                blind=args.blind,
                default_reviewer=args.reviewer,
                reviewer_options=reviewer_options,
            )
            url = f"http://{args.host}:{args.port}"
            print(f"M2.5 reviewer: {url}", flush=True)
            if args.open_browser:
                import webbrowser

                webbrowser.open(url)
            uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
            return 0

        if args.command == "realize":
            from form_model.m1 import write_realization

            payload = write_realization(
                args.form,
                seed=args.seed,
                include_near_misses=args.near_misses,
                analyze=args.analyze,
            )
            serialized = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
            if args.output == "-":
                sys.stdout.write(serialized)
            else:
                Path(args.output).write_text(serialized, encoding="utf-8")
            return 0

        if args.command == "m2-generate":
            from form_model.m2 import write_questions

            payload = write_questions(
                args.form,
                seed=args.seed,
                include_near_misses=args.near_misses,
            )
            serialized = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
            if args.output == "-":
                sys.stdout.write(serialized)
            else:
                Path(args.output).write_text(serialized, encoding="utf-8")
            return 0

        if args.command == "m3-smoke":
            from form_model.m3 import run_m3_smoke

            summary = run_m3_smoke(
                output_dir=args.output_dir,
                device=args.device,
            )
        elif args.command == "m3-train":
            from form_model.m3 import run_m3_config

            summary = run_m3_config(args.config)
        elif args.command == "m4-ingest":
            from form_model.m4_prepare import run_m4_ingestion

            summary = run_m4_ingestion(
                args.archive,
                config_path=args.config,
                rights_path=args.rights,
                output_dir=args.output_dir,
                limit=args.limit,
            )
        elif args.command == "m4-prepare":
            from form_model.m4_prepare import prepare_m4_questions

            summary = prepare_m4_questions(
                args.accepted,
                args.output_dir,
                max_poems=args.max_poems,
            )
        elif args.command == "m4-train":
            from form_model.m4 import run_m4_config

            summary = run_m4_config(args.config)
        elif args.command == "m5-propose":
            from form_model.m5_proposer import run_m5_config

            summary = run_m5_config(args.config)
        elif args.command == "m5-model-propose":
            from form_model.m5_model import run_m5_model_config

            summary = run_m5_model_config(args.config)
        elif args.command == "m2-gate":
            from form_model.m2 import run_m2_gate

            summary = run_m2_gate(
                seeds=tuple(int(value) for value in args.seeds.split(",")),
                output_dir=args.output_dir,
                review_path=args.review_path,
                decision_path=args.decisions,
                use_llm=args.llm,
            )
        elif args.command == "m1-gate":
            from form_model.m1 import run_m1_gate

            summary = run_m1_gate(
                seeds=tuple(int(value) for value in args.seeds.split(",")),
                output_dir=args.output_dir,
            )
        elif args.command == "evaluate-annotations":
            summary = evaluate_annotation_bundle(AnnotationBundle.load(args.data_dir))
            output = Path(args.output_dir)
            output.mkdir(parents=True, exist_ok=True)
            results = summary.pop("results")
            (output / "summary.json").write_text(
                json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            (output / "results.jsonl").write_text(
                "".join(
                    json.dumps(result, ensure_ascii=False) + "\n" for result in results
                ),
                encoding="utf-8",
            )
        elif args.command == "evaluate-haider":
            summary = evaluate_haider(
                args.data_dir,
                analyzer=_analyzer(args),
                output_dir=args.output_dir,
                limit=args.limit,
                split=args.split,
            )
        elif args.command == "evaluate-chicago":
            authors = set(args.authors.split(",")) if args.authors else None
            summary = evaluate_chicago(
                args.data_dir,
                analyzer=_analyzer(args),
                output_dir=args.output_dir,
                limit=args.limit,
                authors=authors,
                split=args.split,
            )
        else:  # pragma: no cover - argparse enforces the command choices
            parser.error(f"Unknown command: {args.command}")
        json.dump(summary, sys.stdout, indent=2, ensure_ascii=False, allow_nan=False)
        sys.stdout.write("\n")
        return 0
    except (FileNotFoundError, ValueError, RuntimeError) as error:
        parser.exit(2, f"form-analyzer: error: {error}\n")
    return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
