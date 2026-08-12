from pathlib import Path

from abscreen.pipeline import AbscreenPipeline


def test_pipeline_scores_sample_fasta(tmp_path: Path):
    root = Path(__file__).resolve().parents[1]
    cfg = root / "configs" / "default.yaml"
    fasta = root / "examples" / "sample.fasta"

    pipe = AbscreenPipeline.from_yaml(str(cfg))
    rows = pipe.score_fasta(str(fasta))

    assert len(rows) == 3
    r0 = rows[0].as_dict()

    for key in [
        "sequence_id",
        "length",
        "hydrophobicity_score",
        "charge_score",
        "isoelectric_point",
        "aggregation_risk_score",
        "solubility_score",
        "abscreen_score",
        "confidence_score",
        "risk_flags",
        "reference",
    ]:
        assert key in r0

    assert r0["length"] == len(rows[0].sequence)
    assert 0.0 <= r0["abscreen_score"] <= 1.0
    assert 0.0 <= r0["confidence_score"] <= 1.0

    outdir = tmp_path / "out"
    outputs = pipe.export(rows, str(outdir))
    assert (outdir / "results.csv").exists()
    assert (outdir / "results.json").exists()
    assert (outdir / "report.md").exists()
    assert outputs["report"].endswith("report.md")
