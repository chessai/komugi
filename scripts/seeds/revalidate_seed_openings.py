#!/usr/bin/env python3
"""KOM-1131: re-validate a seed-openings file against a rules profile.

docs/design/training-rules-ligungi.md section 6.9. Today an illegal prefix
action raises INSIDE A WORKER (``worker.py``'s pre-flight check), which is a
restart storm, not a report. This tool does the check once, offline, over
the whole file: it drops every entry
:func:`~komugi.selfplay.seed_openings.revalidate_seed_entries` cannot replay
cleanly under the target rules profile, counts why, and writes a new file
holding only what survived.

It is also what checks that an entry's cut lies past the draft. A draft can end
as early as ply 2, so the loader
(:func:`~komugi.selfplay.seed_openings.load_seed_openings`) accepts any cut from
ply 2 on (``MIN_DRAFT_CUT``; its floor used to be ``MIN_CUT``, ply 52) and cannot
tell a cut inside a longer draft from one after it. This tool can, because it
replays the entry: one whose lowest cut comes while either side is still
drafting is dropped and counted as ``cut_in_draft``. Run it on every new seed
file before self-play uses it.

A REPLAY TOOL, not a test: it runs under whatever ``GUNGI_MODE`` the seed
file itself was harvested under (the owner invokes it with
``GUNGI_MODE=advanced`` for a real campaign's seed files), and
:func:`~komugi.selfplay.seed_openings.load_seed_openings` already refuses a
file whose ``gungi_mode`` does not match the running one.

Usage::

    GUNGI_MODE=advanced python scripts/seeds/revalidate_seed_openings.py \\
        --in gen_fm2.json --out gen_fm2_lig.json --rules ligungi \\
        --report gen_fm2_lig.report.json
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from komugi.engine.rules import RulesProfile
from komugi.selfplay.seed_openings import (
    load_seed_openings,
    revalidate_seed_entries,
    write_seed_openings,
)


def build_parser() -> argparse.ArgumentParser:
    """Return this script's CLI parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--in",
        dest="in_path",
        type=Path,
        required=True,
        help="the seed-openings file to re-validate",
    )
    parser.add_argument(
        "--out",
        dest="out_path",
        type=Path,
        required=True,
        help="where to write the re-validated file (refused below MIN_SEED_ENTRIES)",
    )
    parser.add_argument(
        "--rules",
        choices=[member.value for member in RulesProfile],
        default=RulesProfile.LIGUNGI.value,
        help="the rules profile every entry is checked against (default ligungi)",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="where to write the drop-reason report JSON; stdout when omitted",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Re-validate the file named by `--in`, write the survivors, report why."""
    args = build_parser().parse_args(argv)
    rules = RulesProfile(args.rules)

    entries, source_sha = load_seed_openings(args.in_path)
    kept, report = revalidate_seed_entries(entries, rules=rules)
    report["source_path"] = str(args.in_path)
    report["source_sha256"] = source_sha
    report["rules"] = rules.value

    out_sha = write_seed_openings(args.out_path, kept)
    report["out_path"] = str(args.out_path)
    report["out_sha256"] = out_sha

    serialized = json.dumps(report, indent=2, sort_keys=True)
    if args.report is None:
        print(serialized)
    else:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(serialized + "\n", encoding="utf-8")
        print(f"wrote {args.report}")
    print(
        f"{report['kept']}/{report['total']} entries kept, wrote {args.out_path} "
        f"({out_sha[:12]})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
