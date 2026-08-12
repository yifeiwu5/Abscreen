import argparse
from pathlib import Path

_DEFAULT_CONFIG = str(Path(__file__).resolve().parents[2] / "configs" / "default.yaml")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="abscreen",
        description="Abscreen solubility / aggregation screening",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="score sequences from fasta")
    run.add_argument("--fasta", required=True)
    run.add_argument(
        "--config",
        default=_DEFAULT_CONFIG,
        help=f"YAML config (default: {_DEFAULT_CONFIG})",
    )
    run.add_argument("--out", required=True)
    run.add_argument(
        "-mode",
        dest="mode",
        default="esol",
        metavar="MODE",
        help="model mode: esol or ab (case-insensitive; default: esol)",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "run":
        import yaml

        from abscreen.modes import parse_mode
        from abscreen.pipeline import AbscreenPipeline

        mode = parse_mode(args.mode)
        with open(args.config, "r", encoding="utf-8") as handle:
            cfg = yaml.safe_load(handle) or {}
        pipe = AbscreenPipeline(cfg, mode=mode)
        rows = pipe.score_fasta(args.fasta)
        outputs = pipe.export(rows, args.out)
        for row in rows:
            line = (
                f"{row.sequence_id}\tlen={row.length}\tabscreen={row.abscreen_score:.4f}\t"
                f"confidence={row.confidence_score:.4f}\taggr={row.aggregation_risk_score:.4f}\t"
                f"flags={','.join(row.risk_flags) or '-'}\tmode={mode}"
            )
            if mode == "ab":
                feats = row.features
                line += (
                    f"\tab_enabled={feats.get('ab_enabled', 0):.0f}"
                    f"\tab_cdr_agg={feats.get('ab_cdr_agg', 0):.4f}"
                    f"\tab_hydro_patch={feats.get('ab_hydro_patch', 0):.4f}"
                    f"\tab_charge_patch={feats.get('ab_charge_patch', 0):.4f}"
                    f"\tabseq_vh_len={feats.get('abseq_vh_len', 0):.0f}"
                    f"\tabseq_vl_len={feats.get('abseq_vl_len', 0):.0f}"
                )
            print(line)
        print("outputs:")
        for k, v in outputs.items():
            print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
