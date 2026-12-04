# Structural-frontier OOD audit for ADMET models

[Preprint (arXiv 2607.10729)](https://arxiv.org/abs/2607.10729) · [Revision overview in Chinese](revisions/2026_11_08/README_ZH.md) · [Revision reproducibility guide](revisions/2026_11_08/README.md)

## Research question

How well do molecular property models generalize to structures with sparse training-set support? We compare scaffold and structural frontier splits across six ADMET endpoints and examine how the frontier definition affects scores and model rankings. The endpoints are blood–brain barrier penetration (BBB), human intestinal absorption (HIA), CYP2D6, drug-induced liver injury (DILI), plasma protein binding (PPBR), and aqueous solubility.

## Results

- **Revision.** Model rankings depend on the endpoint and frontier geometry. For BBB, random forest and logistic regression using Morgan fingerprints have AUROC point estimates of 0.825 and 0.666 on the descriptor frontier, and 0.852 and 0.862 on the Morgan frontier. [BBB results and conditional intervals](revisions/2026_11_08/results/figures_2026_11_08/figure1_bbb_absolute_display.csv)
- **Original study.** In the matched comparison, ERM's primary error on the structural frontier was 130.3% higher on average than on the scaffold split (equal endpoint weights, descriptive 95% interval 52.1% to 246.0%). On the frontier, MV-FREX reduced primary error by an estimated 0.16% relative to ERM (descriptive 95% interval −0.43% to 0.84%). [Statistical summary](results/summary/statistical_summary.json)
- The original benchmark inventory records 468 complete runs, 5,616 metric entries, and 120 split manifests. The repository also includes 27 Lo-Hi and DataSAIL control runs. The revision includes experiment code, protocols, environment records, and selected aggregate results that can be used to recreate seven figures. [Original benchmark inventory](results/summary/completion_summary.json) · [Revision results](revisions/2026_11_08/results/README.md)

## Implications

Different splits select different test molecules and can change class prevalence or regression target distributions. Score differences therefore reflect both model performance and the test populations selected by each evaluation procedure. The original intervals resample endpoints and paired seeds. The revised intervals are conditional on the fitted models and the test molecules or groups selected by the splits. Class prevalence can affect AUPRC and the Brier score. AUROC is invariant to constant reweighting within each class. The CMNPD audit measures agreement with predictions from Pipeline Pilot. [Distribution diagnostics](results/summary/reviewer_endpoint_shift_decomposition_summary.csv) · [Revision experiment protocol](revisions/2026_11_08/docs/revision/EXPERIMENT_PROTOCOL.md)

## Methods

The original matched comparison uses the same grouping rules and a target train/validation/test ratio of 70/10/20. The scaffold control uses seeded, size-aware group allocation. The structural frontier ranks groups by physicochemical distance and neighborhood sparsity, both computed from unlabeled structures. The primary error is 1 − AUROC, 1 − AUPRC, or MAE, depending on the endpoint. The revision compares frontiers defined by physicochemical descriptors and Morgan fingerprints under common grouping and allocation rules, with additional baselines and allocation controls.

### Repository layout

| Path | Contents |
| --- | --- |
| [`revisions/2026_11_08/`](revisions/2026_11_08/) | Revision code, protocols, environments, and results |
| [`src/`](src/) · [`scripts/`](scripts/) · [`tests/`](tests/) | Original implementation, command-line entry points, and tests |
| [`data/external/`](data/external/) · [Data sources and licenses](DATA_LICENSES.md) | Raw TDC inputs and provenance. The CMNPD audit uses `data/CMNPD_1.0_calc_prop.csv`. |
| [`results/summary/`](results/summary/) | Benchmark and control summaries, split diagnostics, sensitivity analyses, and input hashes |
| [`results/runs/`](results/runs/) · [`results/gnn_runs/`](results/gnn_runs/) | Per-run configurations, model weights, and predictions. The revision also uses the [GNN metrics](results/gnn_metrics.csv). |
| [`results/splits/`](results/splits/) · [`results/external_splits/`](results/external_splits/) | Internal split manifests and external Lo-Hi and DataSAIL splits |
| [`figures/`](figures/) · [Figure manifest](figures/figure_manifest.json) | PDF, SVG, and PNG exports of the six original figures and their source data. The manifest records source paths and the original plotting script hash. |

### Rebuild the original summaries from saved runs

Run these commands from the repository root to install the recorded dependencies, run the original tests, and rebuild the summaries and LaTeX tables in `tables/`.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r revisions/2026_11_08/codes/scaffold/requirements-lock.txt
python -m pytest -q tests
python scripts/analyze_results.py
python scripts/make_tables.py
```

### Rerun the original experiments and controls

Run these commands from the repository root. The experiment runner skips completed runs by default. Passing `--force` retrains the model and replaces the outputs for that run.

```bash
python scripts/run_experiments.py --include-ablations --include-linear-control
python scripts/run_experiments.py --splits scaffold_matched --methods ERM --include-linear-control
python scripts/run_experiments.py --splits scaffold_clustered_matched --methods ERM --include-linear-control
python scripts/run_external_splits.py
python scripts/analyze_results.py
python scripts/analyze_external_splits.py
```

| Task | Command or dependency |
| --- | --- |
| Download TDC inputs | `python scripts/download_external_data.py` |
| Recreate Lo-Hi and DataSAIL splits | Run `python scripts/export_harmonized_smiles.py`, then `python scripts/make_external_splits.py`. The split generation step uses Python 3.11, `lohi_splitter`, and `datasail-lite`. |
| Rerun the GNN control | `python scripts/run_gnn_control.py` requires PyTorch Geometric. |
| Audit the inputs and rerun the CMNPD analysis | `python scripts/diagnose.py` writes diagnostics and input hashes. `python scripts/run_cmnpd_audit.py` uses the feature cache, splits, and fitted models from the original benchmark. |
| Rebuild reviewer diagnostics and redraw the original figures | `python scripts/analyze_reviewer_priority1.py` uses saved ERM/MLP predictions with 20,000 bootstrap replicates by default. Then run `python scripts/make_figures.py`. The full figure set requires the CMNPD input and result summaries. Add `--tiff` to export 600 dpi TIFFs. |

The [revision reproducibility guide](revisions/2026_11_08/README.md) covers environments, data preparation, and model fitting.

### License and citation

The repository uses the Academic Research and Reproducibility License (ARRL) v1.0. Third-party data retain their source terms. Please cite the preprint or the software repository when using this project. [Repository license](LICENSE) · [Data sources and licenses](DATA_LICENSES.md)
