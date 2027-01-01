"""`python -m whichvalue.bench`: the BIRD dev benchmark."""

import argparse
import os
import shlex
import sys
from pathlib import Path

import httpx

from whichvalue.bench.client import MODELS, Stop, get_model
from whichvalue.bench.runner import ARMS, DEFAULT_ARMS, Settings, dry_run, run

EXIT_USAGE = 2
EXIT_STOPPED = 3


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m whichvalue.bench",
        description="Run BIRD dev with and without the whichvalue context block.",
    )
    add = parser.add_argument
    add(
        "--data",
        type=Path,
        help="folder of the BIRD dev release dev_20240627 (default: $WHICHVALUE_BIRD)",
    )
    add("--limit", type=int, help="size of a stratified sample (default: all questions)")
    add("--arms", default=",".join(DEFAULT_ARMS), help=f"from {', '.join(ARMS)}")
    add("--use-evidence", action=argparse.BooleanOptionalAction, default=False)
    add(
        "--model",
        default=Settings.model,
        help=f"one of {', '.join(MODELS)} (default: %(default)s)",
    )
    add(
        "--key-env",
        metavar="NAME",
        help="environment variable that holds the Gemini key "
        "(default: $WHICHVALUE_GEMINI_KEY_ENV or GEMINI_API_KEY)",
    )
    add("--concurrency", type=int, default=8, help="requests in flight (default: 8)")
    add("--max-cost", type=float, default=10.0, help="dollar cap of a run folder (default: 10)")
    add("--out", type=Path, default=Path("bench_runs"), help="output folder")
    add("--dry-run", action="store_true", help="build every prompt, call nothing")
    add("--allow-other-data", action="store_true", help="skip the dev.json hash check")
    return parser


def main(
    argv: list[str] | None = None, *, transport: httpx.AsyncBaseTransport | None = None
) -> int:
    argv = sys.argv[1:] if argv is None else argv
    args = _parser().parse_args(argv)
    try:
        key_env = args.key_env
        if key_env is None and get_model(args.model).provider == "gemini":
            key_env = os.environ.get("WHICHVALUE_GEMINI_KEY_ENV") or None
        data = args.data or os.environ.get("WHICHVALUE_BIRD")
        if not data:
            raise ValueError(
                "pass --data or set WHICHVALUE_BIRD to the folder of the BIRD dev release "
                "dev_20240627"
            )
        settings = Settings(
            key_env=key_env,
            data=Path(data),
            out=args.out,
            model=args.model,
            arms=tuple(arm.strip() for arm in args.arms.split(",") if arm.strip()),
            use_evidence=args.use_evidence,
            limit=args.limit,
            concurrency=args.concurrency,
            max_cost=args.max_cost,
            allow_other_data=args.allow_other_data,
        )
        if args.dry_run:
            dry_run(settings)
            return 0
        folder = run(settings, transport=transport)
    except Stop as stop:
        print(f"stopped: {stop}", file=sys.stderr)
        if stop.advice:
            print(stop.advice, file=sys.stderr)
        print(
            f"Replies are saved. {'Then continue' if stop.advice else 'Continue'} with: "
            f"uv run python -m whichvalue.bench {shlex.join(argv)}".rstrip(),
            file=sys.stderr,
        )
        return EXIT_STOPPED
    except (ValueError, FileNotFoundError) as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_USAGE
    print((folder / "report.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
