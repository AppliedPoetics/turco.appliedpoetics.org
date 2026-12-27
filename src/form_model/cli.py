"""Command-line interface for analysis, datasets, training, and inference."""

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
from form_model.generation import DEFAULT_REVIEW_PATH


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


def _add_paraphrase_options(parser: argparse.ArgumentParser) -> None:
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--llm-paraphrases",
        dest="llm_paraphrases",
        action="store_true",
        default=False,
        help="Explicitly opt into LLM question rewrites",
    )
    group.add_argument(
        "--no-llm-paraphrases",
        dest="llm_paraphrases",
        action="store_false",
        help="Keep canonical question text (default)",
    )
    parser.add_argument(
        "--paraphrase-variants",
        type=int,
        default=2,
        help="Number of LLM-written variants per question (default: 2)",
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

    ask = commands.add_parser("ask", help="Ask a trained model about a plain-text poem")
    ask.add_argument("input", help="Poem path, or - for standard input")
    ask.add_argument("question", help="Natural-language question")
    ask.add_argument("--checkpoint", required=True, help="Saved best_model directory")
    ask.add_argument("--forms", help="Comma-separated form choices for identification")
    ask.add_argument("--options", help="Comma-separated choices for other questions")
    ask.add_argument("--device", default="auto")
    ask.add_argument("--max-length", type=int)
    ask.add_argument(
        "--no-phonetic", dest="phonetic", action="store_false", default=None
    )
    ask.add_argument("--json", action="store_true")

    forms = commands.add_parser(
        "forms", help="List analyzer and realizer form capabilities"
    )
    forms.add_argument("--json", action="store_true")

    realize = commands.add_parser(
        "realize", help="Realize a generative form and optional near-misses"
    )
    realize.add_argument("form", help="Built-in form name or generative JSON spec path")
    realize.add_argument("--seed", type=int, default=0)
    realize.add_argument("--near-misses", action="store_true")
    realize.add_argument("--analyze", action="store_true")
    realize.add_argument("--output", "-o", default="-")

    realizer_check = commands.add_parser(
        "validate-realizers", help="Check realizer positives and targeted near-misses"
    )
    realizer_check.add_argument("--output-dir", default="reports/realizer")
    realizer_check.add_argument("--seeds", default="0,1,2")

    question_generate = commands.add_parser(
        "generate-questions", help="Generate typed questions for one realized form"
    )
    question_generate.add_argument("form", help="Built-in form name")
    question_generate.add_argument("--seed", type=int, default=0)
    question_generate.add_argument("--near-misses", action="store_true")
    question_generate.add_argument("--output", "-o", default="-")
    _add_paraphrase_options(question_generate)

    generation_check = commands.add_parser(
        "validate-generation", help="Check generated targets and answering baselines"
    )
    generation_check.add_argument("--output-dir", default="reports/generation")
    generation_check.add_argument("--seeds", default="0")
    generation_check.add_argument("--review-path", default=str(DEFAULT_REVIEW_PATH))
    generation_check.add_argument("--decisions", help="Optional decision log path")
    generation_check.add_argument("--llm", action="store_true")
    _add_paraphrase_options(generation_check)

    dataset = commands.add_parser(
        "dataset", help="Build and inspect frozen training data"
    )
    dataset_commands = dataset.add_subparsers(dest="dataset_command", required=True)
    dataset_build = dataset_commands.add_parser(
        "build", help="Build canonical offline data"
    )
    dataset_build.add_argument("--output", required=True, help="New dataset directory")
    dataset_build.add_argument("--fixtures", help="Fixture JSON configuration")
    dataset_build.add_argument("--poems", help="Optional real-poem JSONL input")
    dataset_build.add_argument("--holdout-forms", default="refrain_octave")
    dataset_build.add_argument(
        "--holdout-operators",
        default="repetition,rhyme",
        help="Semicolon-separated operator combinations; operators use commas",
    )
    dataset_paraphrase = dataset_commands.add_parser(
        "paraphrase", help="Explicitly expand a frozen dataset with an LLM"
    )
    dataset_paraphrase.add_argument("directory")
    dataset_paraphrase.add_argument("--variants", type=int, default=2)
    dataset_show = dataset_commands.add_parser("show", help="Show dataset coverage")
    dataset_show.add_argument("directory")
    dataset_show.add_argument("--json", action="store_true")

    train = commands.add_parser("train", help="Train from a frozen dataset")
    train.add_argument("config")
    train.add_argument("--data", required=True, help="Dataset directory")
    train.add_argument("--smoke", action="store_true", help="Run two optimizer steps")
    train.add_argument("--device")
    train.add_argument("--output-dir")

    pipeline = commands.add_parser(
        "pipeline", help="Run the complete data-and-training pipeline"
    )
    pipeline_commands = pipeline.add_subparsers(dest="pipeline_command", required=True)
    pipeline_run = pipeline_commands.add_parser(
        "run", help="Build a dataset and train from that exact artifact"
    )
    pipeline_run.add_argument("config")
    pipeline_run.add_argument("--data", required=True, help="New dataset directory")
    pipeline_run.add_argument("--fixtures")
    pipeline_run.add_argument("--poems")
    pipeline_run.add_argument("--holdout-forms", default="refrain_octave")
    pipeline_run.add_argument("--holdout-operators", default="repetition,rhyme")
    pipeline_run.add_argument("--paraphrase", action="store_true")
    pipeline_run.add_argument("--paraphrase-variants", type=int, default=2)
    pipeline_run.add_argument("--smoke", action="store_true")
    pipeline_run.add_argument("--device")
    pipeline_run.add_argument("--output-dir")
    pipeline_run.add_argument("--json", action="store_true")

    review = commands.add_parser("review", help="Local human reviewer")
    review_commands = review.add_subparsers(dest="review_command", required=True)
    review_serve = review_commands.add_parser("serve")
    review_serve.add_argument("--host", default="127.0.0.1")
    review_serve.add_argument("--port", type=int, default=8765)
    review_serve.add_argument(
        "--dataset", help="Read the current review file from a dataset"
    )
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
    review_refresh.add_argument("--output-dir", default="data/reviews/generation-v1")
    review_refresh.add_argument("--archive-name", default="archive-v0")
    review_refresh.add_argument("--seeds", default="0")
    review_refresh.add_argument("--reason", required=True)
    _add_paraphrase_options(review_refresh)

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
    haider.add_argument("--output-dir", default="reports/analyzer/haider")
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
    chicago.add_argument("--output-dir", default="reports/analyzer/chicago")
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

        if args.command == "ask":
            from form_model.inference import answer_question, format_prediction

            text = (
                sys.stdin.read()
                if args.input == "-"
                else Path(args.input).read_text(encoding="utf-8")
            )
            result = answer_question(
                text,
                args.question,
                checkpoint=args.checkpoint,
                names=_form_names(args.forms) or None,
                options=(
                    tuple(
                        part.strip() for part in args.options.split(",") if part.strip()
                    )
                    if args.options
                    else None
                ),
                device=args.device,
                max_length=args.max_length,
                phonetic=args.phonetic,
            )
            if args.json:
                json.dump(result, sys.stdout, indent=2, ensure_ascii=False)
                sys.stdout.write("\n")
            else:
                print(format_prediction(result))
            return 0

        if args.command == "forms":
            from form_model.registry import FORM_REGISTRY

            if args.json:
                summary = {
                    name: {
                        "display_name": form.display_name,
                        "analyzer_spec": form.can_analyze_named_form,
                        "realizer_spec": form.can_realize,
                    }
                    for name, form in FORM_REGISTRY.items()
                }
                json.dump(summary, sys.stdout, indent=2, ensure_ascii=False)
                sys.stdout.write("\n")
                return 0
            else:
                print("NAME                    ANALYZER SPEC    REALIZER SPEC")
                for name, form in FORM_REGISTRY.items():
                    analyzer = "yes" if form.can_analyze_named_form else "no"
                    realizer = "yes" if form.can_realize else "no"
                    print(f"{name:<23} {analyzer:<16} {realizer}")
                return 0

        if args.command == "dataset":
            from form_model.dataset import (
                build_dataset,
                format_manifest,
                load_dataset,
                paraphrase_dataset,
            )

            if args.dataset_command == "build":
                fixtures = (
                    json.loads(Path(args.fixtures).read_text(encoding="utf-8"))
                    if args.fixtures
                    else None
                )
                holdout_operators = tuple(
                    tuple(part.strip() for part in combo.split(",") if part.strip())
                    for combo in args.holdout_operators.split(";")
                    if combo.strip()
                )
                summary = build_dataset(
                    args.output,
                    fixtures=fixtures,
                    poems_path=args.poems,
                    holdout_forms=tuple(
                        part.strip()
                        for part in args.holdout_forms.split(",")
                        if part.strip()
                    ),
                    holdout_operators=holdout_operators,
                )
            elif args.dataset_command == "paraphrase":
                summary = paraphrase_dataset(args.directory, variants=args.variants)
            else:
                _, summary = load_dataset(args.directory)
            if args.dataset_command == "show" and args.json:
                json.dump(summary, sys.stdout, indent=2, ensure_ascii=False)
                sys.stdout.write("\n")
                return 0
            print(format_manifest(summary))
            return 0

        if args.command == "pipeline":
            from form_model.pipeline import format_pipeline_result, run_pipeline

            result = run_pipeline(
                config=args.config,
                data=args.data,
                fixtures=(
                    json.loads(Path(args.fixtures).read_text(encoding="utf-8"))
                    if args.fixtures
                    else None
                ),
                poems_path=args.poems,
                holdout_forms=tuple(
                    part.strip()
                    for part in args.holdout_forms.split(",")
                    if part.strip()
                ),
                holdout_operators=tuple(
                    tuple(part.strip() for part in combo.split(",") if part.strip())
                    for combo in args.holdout_operators.split(";")
                    if combo.strip()
                ),
                paraphrase=args.paraphrase,
                paraphrase_variants=args.paraphrase_variants,
                smoke=args.smoke,
                device=args.device,
                output_dir=args.output_dir,
            )
            if args.json:
                json.dump(result, sys.stdout, indent=2, ensure_ascii=False)
                sys.stdout.write("\n")
            else:
                print(format_pipeline_result(result))
            return 0

        if args.command == "train":
            from form_model.training import run_training

            summary = run_training(
                args.config,
                data=args.data,
                smoke=args.smoke,
                device=args.device,
                output_dir=args.output_dir,
            )
        elif args.command == "review":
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
                    llm_paraphrases=args.llm_paraphrases,
                    paraphrase_variants=args.paraphrase_variants,
                )
                json.dump(summary, sys.stdout, indent=2, ensure_ascii=False)
                sys.stdout.write("\n")
                return 0
            if args.host not in {"127.0.0.1", "localhost", "::1"}:
                raise ValueError(
                    "The reviewer is local-only; use an SSH tunnel for remote access"
                )
            import uvicorn

            from form_model.review_app import create_app
            from form_model.reviews import ReviewStore

            review_file = Path(args.review_file)
            if args.dataset:
                dataset_root = Path(args.dataset)
                manifest = json.loads(
                    (dataset_root / "manifest.json").read_text(encoding="utf-8")
                )
                review_file = dataset_root / manifest["review_file"]
            decision_path = (
                Path(args.decisions)
                if args.decisions
                else review_file.with_name("decisions.jsonl")
            )
            store = ReviewStore(review_file, decision_path)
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
            print(f"Reviewer: {url}", flush=True)
            if args.open_browser:
                import webbrowser

                webbrowser.open(url)
            uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
            return 0

        if args.command == "realize":
            from form_model.realization import write_realization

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

        if args.command == "generate-questions":
            from form_model.generation import write_questions

            payload = write_questions(
                args.form,
                seed=args.seed,
                include_near_misses=args.near_misses,
                llm_paraphrases=args.llm_paraphrases,
                paraphrase_variants=args.paraphrase_variants,
            )
            serialized = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
            if args.output == "-":
                sys.stdout.write(serialized)
            else:
                Path(args.output).write_text(serialized, encoding="utf-8")
            return 0

        if args.command == "validate-generation":
            from form_model.generation import run_generation_checks

            summary = run_generation_checks(
                seeds=tuple(int(value) for value in args.seeds.split(",")),
                output_dir=args.output_dir,
                review_path=args.review_path,
                decision_path=args.decisions,
                use_llm=args.llm,
                llm_paraphrases=args.llm_paraphrases,
                paraphrase_variants=args.paraphrase_variants,
            )
        elif args.command == "validate-realizers":
            from form_model.realization import run_realizer_checks

            summary = run_realizer_checks(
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
