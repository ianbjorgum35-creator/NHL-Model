"""Command-line entrypoint.

    python -m nhl_model.cli init-db
    python -m nhl_model.cli import-schedule 2026-07-15
    python -m nhl_model.cli validate

Each subcommand is intentionally a single step from the Step 18 daily
sequence rather than one big "run everything" command, so a failure names
exactly which stage broke.
"""

from __future__ import annotations

import argparse
import sys
from datetime import date

from nhl_model.db.db import init_db
from nhl_model.workflow import daily


def cmd_init_db(_: argparse.Namespace) -> None:
    init_db()
    print("Database initialized.")


def cmd_import_schedule(args: argparse.Namespace) -> None:
    from nhl_model.db.db import session
    d = date.fromisoformat(args.date)
    with session() as conn:
        n = daily.step1_import_schedule(conn, d)
    print(f"Imported/updated {n} games for {d.isoformat()}.")


def cmd_validate(_: argparse.Namespace) -> None:
    from nhl_model.db.db import session
    from nhl_model.validate import run_all_checks
    with session() as conn:
        issues = run_all_checks(conn)
    if not issues:
        print("No data quality issues found.")
        return
    for issue in issues:
        print(f"[{issue.severity}] {issue.check} game_id={issue.game_id}: {issue.detail}")
    sys.exit(1 if any(i.severity == "error" for i in issues) else 0)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="nhl_model")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("init-db").set_defaults(func=cmd_init_db)

    p_schedule = sub.add_parser("import-schedule")
    p_schedule.add_argument("date", help="ISO date, e.g. 2026-07-15")
    p_schedule.set_defaults(func=cmd_import_schedule)

    sub.add_parser("validate").set_defaults(func=cmd_validate)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
