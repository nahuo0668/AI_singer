"""Command line interface.

Examples
--------
    ai-singer info
    ai-singer phonemes --lyric "你好 world"
    ai-singer voices list
    ai-singer blend create --name "A x B" --base A
    ai-singer blend add --name "A x B" --seed B --timbre 0.6
    ai-singer synth --voice A --score score.json --out out.wav
    ai-singer dataset import --name demo --folder wavs --metadata meta.csv
    ai-singer train --dataset demo --voice MyVoice --epochs 100
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from .config import AUDIO, RUNTIME, ensure_dirs, settings
from .phoneme import PhoneSet, PhonemeFrontend
from .voices import VoiceLibrary


def _print(obj) -> None:
    print(json.dumps(obj, ensure_ascii=False, indent=2, default=str))


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )


# ---------------------------------------------------------------------------
# commands
# ---------------------------------------------------------------------------
def cmd_info(args) -> int:
    from .engine import SynthEngine

    _print(SynthEngine(lazy=True).info())
    return 0


def cmd_settings(args) -> int:
    _print(settings())
    return 0


def cmd_phonemes(args) -> int:
    ps = PhoneSet.build()
    if args.list:
        _print(
            {
                "count": len(ps),
                "languages": ps.languages(),
                "items": [
                    {"symbol": p.symbol, "lang": p.lang, "kind": p.kind} for p in ps
                ][: args.limit],
            }
        )
        return 0
    fe = PhonemeFrontend(ps)
    res = fe.convert(args.lyric or "")
    _print({"lyric": args.lyric, "symbols": res.symbols, "languages": res.languages, "unknown": res.unknown})
    return 0


def cmd_voices(args) -> int:
    lib = VoiceLibrary()
    if args.action == "list":
        _print({"voices": [v.to_dict() for v in lib.list()], "stats": lib.stats()})
    elif args.action == "get":
        _print(lib.require(args.name).to_dict())
    elif args.action == "delete":
        print("deleted" if lib.delete(args.name) else "not found")
    elif args.action == "create":
        if args.base:
            _print(lib.create_blend(args.name, args.base).to_dict())
        else:
            _print(lib.create_single(args.name, language=args.language).to_dict())
    elif args.action == "condition":
        cond = lib.condition(args.name)
        _print({k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in cond.items()})
    return 0


def cmd_blend(args) -> int:
    from .cloning import VoiceBlender

    b = VoiceBlender()
    if args.action == "create":
        _print(b.create(args.name, args.base).to_dict())
    elif args.action == "add":
        _print(b.add(args.name, args.seed, timbre=args.timbre, style=args.style, link=args.link).to_dict())
    elif args.action == "set":
        _print(b.set_weights(args.name, args.seed, timbre=args.timbre, style=args.style, link=args.link).to_dict())
    elif args.action == "remove":
        _print(b.remove(args.name, args.seed).to_dict())
    elif args.action == "get":
        _print(VoiceLibrary().require(args.name).to_dict())
    return 0


def cmd_clone(args) -> int:
    from .cloning import VoiceCloner

    v = VoiceCloner().clone(
        args.name, args.audio, language=args.language, max_seconds=args.max_seconds
    )
    _print(v.to_dict())
    return 0


def cmd_dataset(args) -> int:
    from .training import VoicebankDataset

    if args.action == "import":
        ds = VoicebankDataset(args.name)
        ds.add_folder(args.folder, args.metadata, language=args.language)
        ds.coarse_align()
        ds.phoneset = PhoneSet.build()
        ds.save()
        _print(ds.stats())
    elif args.action == "stats":
        _print(VoicebankDataset.load(args.name).stats())
    elif args.action == "align":
        ds = VoicebankDataset.load(args.name)
        _print({"aligned": ds.coarse_align(), "stats": ds.save() or ds.stats()})
    return 0


def cmd_train(args) -> int:
    from .training import VoicebankDataset, VoicebankTrainer

    ds = VoicebankDataset.load(args.dataset)
    if not ds.utterances:
        print(f"dataset not found or empty: {args.dataset}", file=sys.stderr)
        return 1
    res = VoicebankTrainer(ds).train(
        args.voice,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        init_from=args.init_from,
        device=RUNTIME.resolved_device(),
    )
    _print({k: v for k, v in res.items() if k != "history"})
    return 0


def cmd_synth(args) -> int:
    from .engine import Score, SynthEngine, SynthesisRequest

    data = json.loads(Path(args.score).read_text(encoding="utf-8"))
    score = Score.from_dict(data)
    engine = SynthEngine(device=RUNTIME.resolved_device())
    res = engine.synthesize(
        SynthesisRequest(
            score=score,
            voice=args.voice,
            control=args.control,
            pitch_shift=args.pitch_shift,
            auto_shift=not args.no_auto_shift,
            n_steps=args.steps,
            cfg=args.cfg,
            output_path=args.out,
        )
    )
    _print({k: v for k, v in res.items() if k != "audio"})
    return 0


def cmd_convert(args) -> int:
    from .conversion import SVCEngine, SVCRequest

    res = SVCEngine(device=RUNTIME.resolved_device(), lazy=False).convert(
        SVCRequest(
            source=args.source,
            reference=args.reference,
            output_path=args.out,
            pitch_shift=args.pitch_shift,
            auto_shift=not args.no_auto_shift,
            n_steps=args.steps,
            cfg=args.cfg,
            segment_seconds=args.segment_seconds,
        )
    )
    _print({k: v for k, v in res.items() if k != "audio"})
    return 0


def cmd_serve(args) -> int:
    import uvicorn

    from .api import create_app

    app = create_app()
    print(f"AI_singer API on http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


# ---------------------------------------------------------------------------
# parser
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ai-singer", description="AI voice library studio")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("info", help="engine and environment summary")
    s.set_defaults(func=cmd_info)

    s = sub.add_parser("settings", help="print the resolved configuration")
    s.set_defaults(func=cmd_settings)

    s = sub.add_parser("phonemes", help="inspect or convert phonemes")
    s.add_argument("--lyric", help="lyric to convert")
    s.add_argument("--list", action="store_true", help="list the inventory")
    s.add_argument("--limit", type=int, default=40)
    s.set_defaults(func=cmd_phonemes)

    s = sub.add_parser("voices", help="voice library")
    s.add_argument("action", choices=["list", "get", "create", "delete", "condition"])
    s.add_argument("--name")
    s.add_argument("--base")
    s.add_argument("--language", default="zh")
    s.set_defaults(func=cmd_voices)

    s = sub.add_parser("blend", help="blended voices")
    s.add_argument("action", choices=["create", "add", "set", "remove", "get"])
    s.add_argument("--name")
    s.add_argument("--base")
    s.add_argument("--seed")
    s.add_argument("--timbre", type=float)
    s.add_argument("--style", type=float)
    s.add_argument("--link", action="store_true")
    s.set_defaults(func=cmd_blend)

    s = sub.add_parser("clone", help="clone a voice from reference audio")
    s.add_argument("--name", required=True)
    s.add_argument("--audio", required=True)
    s.add_argument("--language", default="zh")
    s.add_argument("--max-seconds", type=float, default=10.0)
    s.set_defaults(func=cmd_clone)

    s = sub.add_parser("dataset", help="voicebank datasets")
    s.add_argument("action", choices=["import", "stats", "align"])
    s.add_argument("--name", required=True)
    s.add_argument("--folder")
    s.add_argument("--metadata")
    s.add_argument("--language", default="zh")
    s.set_defaults(func=cmd_dataset)

    s = sub.add_parser("train", help="train a voicebank")
    s.add_argument("--dataset", required=True)
    s.add_argument("--voice", required=True)
    s.add_argument("--epochs", type=int, default=100)
    s.add_argument("--batch-size", type=int, default=4)
    s.add_argument("--learning-rate", type=float, default=1e-4)
    s.add_argument("--init-from")
    s.set_defaults(func=cmd_train)

    s = sub.add_parser("synth", help="synthesize singing from a score")
    s.add_argument("--voice", required=True)
    s.add_argument("--score", required=True, help="JSON score file")
    s.add_argument("--out", required=True)
    s.add_argument("--control", choices=["melody", "score"], default="melody")
    s.add_argument("--pitch-shift", type=int, default=0)
    s.add_argument("--no-auto-shift", action="store_true")
    s.add_argument("--steps", type=int)
    s.add_argument("--cfg", type=float)
    s.set_defaults(func=cmd_synth)

    s = sub.add_parser("convert", help="replace a vocal's timbre (SVC)")
    s.add_argument("--source", required=True, help="vocal track to be replaced")
    s.add_argument("--reference", required=True, help="voice that should sing it")
    s.add_argument("--out", required=True)
    s.add_argument("--pitch-shift", type=int, default=0, help="semitones; 0 = auto")
    s.add_argument("--no-auto-shift", action="store_true")
    s.add_argument("--steps", type=int, default=32)
    s.add_argument("--cfg", type=float, default=3.0)
    s.add_argument("--segment-seconds", type=float, default=20.0)
    s.set_defaults(func=cmd_convert)

    s = sub.add_parser("serve", help="run the local Web API")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8765)
    s.set_defaults(func=cmd_serve)
    return p


def main(argv: list[str] | None = None) -> int:
    ensure_dirs()
    args = build_parser().parse_args(argv)
    _setup_logging(args.verbose)
    try:
        return int(args.func(args) or 0)
    except KeyboardInterrupt:
        return 130
    except Exception as exc:  # noqa: BLE001 - CLI reports, never tracebacks by default
        if args.verbose:
            raise
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
