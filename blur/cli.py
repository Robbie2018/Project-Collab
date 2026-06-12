"""CLI entry point.

  blur enroll <user_id> <image...> [--db PATH] [--no-opt-in]
  blur optout <user_id> [--db PATH]
  blur process <input> <output> [--db PATH] [--threshold F] [--streak N] [--debug]
  blur users [--db PATH]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

DEFAULT_DB = "blur_users.db"


def _add_db_arg(p: argparse.ArgumentParser) -> None:
    p.add_argument("--db", default=DEFAULT_DB, help=f"SQLite db path (default: {DEFAULT_DB})")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="blur",
        description="Blur faces of people who haven't opted in to being recorded.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_enroll = sub.add_parser("enroll", help="Enroll a user from face image(s)")
    p_enroll.add_argument("user_id")
    p_enroll.add_argument("images", nargs="+", help="Image files, each with exactly one face")
    p_enroll.add_argument(
        "--no-opt-in", action="store_true",
        help="Enroll without opting in (user stays blurred)",
    )
    _add_db_arg(p_enroll)

    p_optout = sub.add_parser("optout", help="Set a user's opted_in flag to false")
    p_optout.add_argument("user_id")
    _add_db_arg(p_optout)

    p_process = sub.add_parser("process", help="Blur a video")
    p_process.add_argument("input")
    p_process.add_argument("output")
    p_process.add_argument("--threshold", type=float, default=None, help="Match threshold")
    p_process.add_argument("--streak", type=int, default=None, help="Frames to clear a track")
    p_process.add_argument("--debug", action="store_true", help="Draw boxes and labels")
    p_process.add_argument(
        "--detector", choices=["insightface", "opencv"], default="insightface",
        help="opencv = detection-only fallback: no recognition, EVERY face blurred",
    )
    _add_db_arg(p_process)

    p_users = sub.add_parser("users", help="List enrolled users")
    _add_db_arg(p_users)

    p_ui = sub.add_parser("ui", help="Launch the local web UI")
    p_ui.add_argument("--port", type=int, default=7860)
    _add_db_arg(p_ui)

    return parser


def cmd_ui(args: argparse.Namespace) -> int:
    from .webui import run

    run(args.db, args.port)
    return 0


def cmd_enroll(args: argparse.Namespace) -> int:
    import cv2

    from .detection import InsightFaceDetector, embed_image
    from .storage import SQLiteUserStore

    store = SQLiteUserStore(args.db)
    detector = InsightFaceDetector()
    store.upsert_user(args.user_id, opted_in=not args.no_opt_in)
    ok = 0
    for path in args.images:
        img = cv2.imread(path)
        if img is None:
            print(f"  SKIP {path}: cannot read image", file=sys.stderr)
            continue
        try:
            emb = embed_image(detector, img)
        except ValueError as e:
            print(f"  SKIP {path}: {e}", file=sys.stderr)
            continue
        store.add_embedding(args.user_id, emb)
        ok += 1
        print(f"  OK   {path}")
    status = "opted in" if not args.no_opt_in else "NOT opted in"
    print(f"enrolled '{args.user_id}' with {ok}/{len(args.images)} image(s), {status}")
    return 0 if ok > 0 else 1


def cmd_optout(args: argparse.Namespace) -> int:
    from .storage import SQLiteUserStore

    store = SQLiteUserStore(args.db)
    if store.get_user(args.user_id) is None:
        print(f"unknown user: {args.user_id}", file=sys.stderr)
        return 1
    store.upsert_user(args.user_id, opted_in=False)
    print(f"'{args.user_id}' opted out — their face will now be blurred")
    return 0


def cmd_process(args: argparse.Namespace) -> int:
    from .decision import DecisionConfig
    from .detection import make_detector
    from .matching import Matcher
    from .pipeline import BlurPipeline
    from .storage import SQLiteUserStore

    if not Path(args.input).exists():
        print(f"input not found: {args.input}", file=sys.stderr)
        return 1

    store = SQLiteUserStore(args.db)
    matcher = Matcher(store)
    config = DecisionConfig()
    if args.threshold is not None:
        config.match_threshold = args.threshold
    if args.streak is not None:
        config.clear_streak = args.streak

    if args.detector == "opencv":
        print("opencv detector: detection only — EVERY face will be blurred")
    else:
        n_enrolled = len(store.opted_in_users())
        print(f"{n_enrolled} opted-in user(s) enrolled; everyone else gets blurred")
    print("loading face models...")
    pipeline = BlurPipeline(
        detector=make_detector(args.detector),
        matcher=matcher,
        decision_config=config,
        debug=args.debug,
    )
    print(f"processing {args.input} -> {args.output}")
    stats = pipeline.process_video(args.input, args.output, progress=True)
    from .encode import reencode_h264

    reencode_h264(args.output)
    print(
        f"done: {stats.frames} frames, "
        f"{stats.total_blurred} face-frames blurred, "
        f"{stats.total_cleared} face-frames cleared"
    )
    if args.detector != "opencv":
        print(stats.similarity_summary())
        print(f"(match threshold: {config.match_threshold}, clear streak: {config.clear_streak})")
    return 0


def cmd_users(args: argparse.Namespace) -> int:
    import sqlite3

    from .storage import SQLiteUserStore

    store = SQLiteUserStore(args.db)
    conn = sqlite3.connect(args.db)
    rows = conn.execute("SELECT user_id FROM users ORDER BY user_id").fetchall()
    if not rows:
        print("no users enrolled")
        return 0
    for (user_id,) in rows:
        user = store.get_user(user_id)
        assert user is not None
        flag = "opted-in " if user.opted_in else "OPTED-OUT"
        print(f"  {flag}  {user.user_id}  ({len(user.embeddings)} embedding(s))")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    handlers = {
        "enroll": cmd_enroll,
        "optout": cmd_optout,
        "process": cmd_process,
        "users": cmd_users,
        "ui": cmd_ui,
    }
    return handlers[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
