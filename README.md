**English** | [中文](README_zh.md)

# Abscreen

Sequence-based solubility / aggregation risk screening.

## Install

```bash
python -m pip install -e .
```

Dependencies: `biopython`, `numpy`, `pandas`, `pyyaml`, `scikit-learn`, `joblib`

## Usage

Choose a model with `-mode` (case-insensitive):

- `esol`: general solubility model (default)
- `ab`: antibody / Fv developability model (enables VH/VL sequence features)

```bash
abscreen run --fasta examples/sample.fasta --out /tmp/abscreen_out -mode esol
abscreen run --fasta examples/sample.fasta --out /tmp/abscreen_out -mode ab
```

```python
from abscreen import AbscreenPipeline

pipe = AbscreenPipeline.from_yaml("configs/default.yaml", mode="esol")
results = pipe.score_fasta("examples/sample.fasta")
print(results[0].abscreen_score)

pipe_ab = AbscreenPipeline.from_yaml("configs/default.yaml", mode="ab")
```

Main outputs: `abscreen_score`, `aggregation_risk_score`, `risk_flags`, `results.csv`.  
With `mode=ab`, additional `ab_*` / `abseq_*` fields are written.

Weight directories: `artifacts/esol/`, `artifacts/ab/`.

## Benchmark

Abscreen metrics are nested cross-validation out-of-fold scores. Protein-Sol is evaluated under the same label definitions as a baseline.

### eSOL

Public eSOL set, n=2653; soluble if solubility ≥ 30%.

| | AUC | Spearman |
| --- | --- | --- |
| **Abscreen (`esol`)** | **0.807** | **0.655** |
| Protein-Sol | 0.763 | 0.568 |

### Antibody developability

FLAb multi-assay deduplicated Fv set, n=7759. Labels: within-assay percentile developability (higher-is-better), median-split binary labels; continuous target = mean rank × 100.

| | AUC | Spearman |
| --- | --- | --- |
| **Abscreen (`ab`)** | **0.822** | **0.624** |
| Protein-Sol | 0.515 | 0.025 |

## Citations

See [docs/CITATIONS.md](docs/CITATIONS.md).

## Data and training

### eSOL mode (`-mode esol`)

- **Train / test data**: public *E. coli* cell-free solubility percentages from Niwa et al. (eSOL), n=2653.
- **Labels**: continuous target = solubility_pct; binary soluble if ≥ 30%.
- **Split**: 5-fold nested stratified cross-validation; report outer-fold out-of-fold AUC / Spearman. After inner-fold hyperparameter search, fit deploy weights on the full set.
- **Features**: sequence composition and physicochemical channels (no antibody head).

### Antibody mode (`-mode ab`)

- **Train / test data**: public antibody developability assays aggregated by [FLAb](https://github.com/Graylab/FLAb) (aggregation, polyreactivity, expression, thermal stability, etc., including Jain et al. 2017). Deduplicated by heavy[+linker+light] sequence, n=7759.
- **Labels**: within each assay, percentile-rank and orient so higher is better; average across assays for the same Fv to obtain developability; median split for binary labels; continuous target = `100 × developability`.
- **Split**: same 5-fold nested stratified CV protocol; report out-of-fold metrics; fit full-set weights to `artifacts/ab/`.
- **Training strategy**: train independently on the antibody set (weights are not transferred from `esol`). Enable antibody-aware VH/VL sequence features (charge asymmetry, CDR-neighborhood hydrophobicity/aromaticity, liability motifs, κ/λ heuristics, etc.) for both training and inference.

Deploy two independent weight sets: use `esol` for general sequences and `ab` for antibody / scFv / VHH screening.

## Notice

This method has not undergo more rigorous testing thus is not recommonded to direct use

2210240103@csu.edu.cn

## License

MIT — see `LICENSE`.
