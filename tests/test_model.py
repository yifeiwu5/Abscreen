from pathlib import Path

import pytest

from abscreen.model import AbscreenModel, default_artifacts_dir
from abscreen.modes import parse_mode, artifacts_for_mode
from abscreen.pipeline import AbscreenPipeline
from abscreen.ab_aware import AbAwarePatches, _detect_antibody
from abscreen.encoder import SharedResidueEncoder
from abscreen.composition import composition_feature_vector
from abscreen.ab_sequence import ab_sequence_features, split_vh_vl


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = default_artifacts_dir()


@pytest.fixture(scope="module")
def artifacts_ready():
    need = [
        ARTIFACTS / "esol" / "composition_calibrator.json",
        ARTIFACTS / "ab" / "composition_calibrator.json",
    ]
    if not all(p.exists() for p in need):
        pytest.skip("artifacts/esol or artifacts/ab missing")
    return ARTIFACTS


def test_parse_mode_case_insensitive():
    assert parse_mode("ESOL") == "esol"
    assert parse_mode("Ab") == "ab"
    assert parse_mode("antibody") == "ab"


def test_artifacts_for_mode(artifacts_ready):
    assert artifacts_for_mode("esol").name == "esol"
    assert artifacts_for_mode("AB").name == "ab"


def test_encoder_shapes():
    enc = SharedResidueEncoder()
    e = enc.encode("ACDEFGHIKLMNPQRSTVWY" * 5)
    assert e.one_hot.shape[0] == 100
    assert e.phys.shape == (100, 5)


def test_composition_vector_dim():
    v = composition_feature_vector(
        "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGDNLVMEAQVMTNSKGSSGTKG"
    )
    assert v.shape == (36,)


def test_ab_detection_nanobody_like():
    seq = (
        "QVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRFTISRDNSKNTLYLQMNSLRAEDTAVYYCAK"
        "DIQYGNYWYFDVWGQGTLVTVSS"
    )
    assert _detect_antibody(seq) is True
    ab = AbAwarePatches().predict(SharedResidueEncoder().encode(seq))
    assert ab["ab_enabled"] == 1.0


def test_split_scfv_linker():
    vh = "EVQLVESGGGLVQPGGSLRLSCAASGFNIKDTYIHWVRQAPGKGLEWVARIYPTNGYTRYADSVKGRFTISADTSKNTAYLQMNSLRAEDTAVYYCSRWGGDGFYAMDYWGQGTLVTVSS"
    vl = "DIQMTQSPSSLSASVGDRVTITCRASQDVNTAVAWYQQKPGKAPKLLIYSASFLYSGVPSRFSGSRSGTDFTLTISSLQPEDFATYYCQQHYTTPPTFGQGTKVEIK"
    linker = "GGGGSGGGGSGGGGS"
    a, b, L = split_vh_vl(vh + linker + vl)
    assert a == vh and b == vl and L == len(linker)
    feats = ab_sequence_features(vh + linker + vl, heavy=vh, light=vl)
    assert feats["abseq_is_paired"] == 1.0


def test_model_predict_esol(artifacts_ready):
    m = AbscreenModel.from_artifacts(artifacts_ready / "esol", enable_ab=False)
    pred = m.predict(
        "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGDNLVMEAQVMTNSKGSSGTKG",
        force_ab=False,
    )
    assert 0.0 <= float(pred["abscreen_score"]) <= 1.5


def test_pipeline_modes(artifacts_ready, tmp_path):
    cfg = ROOT / "configs" / "default.yaml"
    fasta = ROOT / "examples" / "sample.fasta"
    for mode in ("esol", "ab"):
        pipe = AbscreenPipeline.from_yaml(str(cfg), mode=mode)
        rows = pipe.score_fasta(str(fasta))
        assert len(rows) == 3
        assert "abscreen_score" in rows[0].as_dict()
        out = pipe.export(rows, str(tmp_path / mode))
        assert Path(out["csv"]).exists()
