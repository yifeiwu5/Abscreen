[English](README.md) | **中文**

# Abscreen

序列可溶性 / 聚集风险初筛。

## 安装

```bash
python -m pip install -e .
```

依赖：`biopython`、`numpy`、`pandas`、`pyyaml`、`scikit-learn`、`joblib`

## 使用

`-mode` 选择模型（不区分大小写）：

- `esol`：通用可溶性模型（默认）
- `ab`：抗体 / Fv 可开发性模型（自动启用 VH/VL 序列特征）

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

主要输出：`abscreen_score`、`aggregation_risk_score`、`risk_flags`、`results.csv`。  
`mode=ab` 时额外输出 `ab_*` / `abseq_*` 指标。

权重目录：`artifacts/esol/`、`artifacts/ab/`。

## Benchmark

Abscreen 指标为 nested cross-validation 的 out-of-fold 结果；Protein-Sol 在相同标签定义下作为对照。

### eSOL

公开 eSOL 集，n=2653，可溶阈值 solubility ≥ 30%。

| | AUC | Spearman |
| --- | --- | --- |
| **Abscreen (`esol`)** | **0.807** | **0.655** |
| Protein-Sol | 0.763 | 0.568 |

### 抗体可开发性

FLAb 多 assay 去重 Fv 集，n=7759；标签为 within-assay 百分位 developability 的中位数二分类，连续目标为 mean rank × 100。

| | AUC | Spearman |
| --- | --- | --- |
| **Abscreen (`ab`)** | **0.822** | **0.624** |
| Protein-Sol | 0.515 | 0.025 |

## Citations

数据与对照方法引用见 [docs/CITATIONS.md](docs/CITATIONS.md)。

## 数据与训练说明

### eSOL 模式（`-mode esol`）

- **训练 / 测试数据**：Niwa et al. 公开的 *E. coli* 无细胞表达可溶性百分比集合（eSOL），n=2653。
- **标签**：连续目标为 solubility_pct；二分类阈值为 ≥ 30% 视为可溶。
- **划分**：5-fold nested stratified cross-validation；报告外折 out-of-fold AUC / Spearman。超参见内折搜索后，在全量数据上拟合部署权重。
- **特征**：序列组成与物理化学通道（不含抗体专用头）。

### 抗体模式（`-mode ab`）

- **训练 / 测试数据**：经 [FLAb](https://github.com/Graylab/FLAb) 汇总的公开抗体 developability 测定（聚集、多反应性、表达、热稳定等），含 Jain et al. 2017 等来源。按 heavy[+linker+light] 序列去重后 n=7759。
- **标签**：每个 assay 内按测定方向做百分位排序并归一化为“越高越好”；同一 Fv 跨 assay 取平均得 developability；中位数划分二分类标签；连续目标为 `100 × developability`。
- **划分**：同样采用 5-fold nested stratified CV，报告 out-of-fold 指标；全量拟合得到 `artifacts/ab/`。
- **训练策略**：在抗体数据集上独立训练（不从 `esol` 权重迁移）。训练与推理均启用抗体 VH/VL 序列特征（电荷不对称、CDR 邻域疏水/芳香、liability motif、κ/λ 启发式等）。

两套权重独立部署：通用序列用 `esol`，抗体 / scFv / VHH 初筛用 `ab`。

## 作者

NitroMint（[2210240103@csu.edu.cn](mailto:2210240103@csu.edu.cn)）

## License

MIT — 见 `LICENSE`。
