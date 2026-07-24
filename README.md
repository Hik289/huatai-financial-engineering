# Huatai Financial Engineering

<p align="center">
  <a href="#license"><img src="https://img.shields.io/badge/license-pending-0E7C66.svg" alt="License"></a> <a href="#paper-or-reference"><img src="https://img.shields.io/badge/paper-reference-1F4E79.svg" alt="Paper or reference"></a> <img src="https://img.shields.io/badge/language-Python-3776AB.svg" alt="Python">
</p>

<p align="center">
  <strong>Research modules for factors, index enhancement, industry allocation, and crowding analysis.</strong>
</p>

<p align="center">
  <img src="assets/readme-figure.png" alt="Huatai Financial Engineering overview" width="100%">
</p>

**Figure 1.** The overview figure shows how raw market data can move through factor construction, risk modeling, allocation, optimization, and reporting across the project folders.

## Scope

This repository is organized as a conference-style research artifact for factor, risk, allocation, and crowding research tracks. Huatai Financial Engineering collects several applied financial-engineering workstreams under one repository: Barra-style factor calculation, MATLAB index enhancement, macro industry allocation, and crowding analytics.

The README is structured for fast inspection by reviewers and future collaborators: it states the artifact scope, the main entry points, the reproduction path, and the outputs that should be checked after a run.

## Artifact Contents

| Component | Role |
| --- | --- |
| `Barra因子计算/` | factor exposure and risk-model calculation assets. |
| `matlab-指数增强策略/` | MATLAB index-enhancement strategy code. |
| `宏观视角下的行业配置/` | macro-driven industry allocation workstream. |
| `拥挤度计算代码修正版/` | crowding metric calculation code. |
| `行业景气度周频策略/` | weekly industry-prosperity strategy materials. |

## Reproduction Guide

1. `git clone git@github.com:Hik289/huatai-financial-engineering.git`
2. Open the folder for the research track you want to run.
3. For Python scripts, create a local environment with `numpy`, `pandas`, `scipy`, `matplotlib`, and `openpyxl`.
4. For MATLAB tracks, add the repository folder to the MATLAB path before running the step scripts.

For a full rerun, record the data window, random seed, software versions, machine type, and command used for each experiment. Keep raw datasets outside Git unless they are small public fixtures.

## Experimental Workflow

| Stage | What to Check |
| --- | --- |
| Setup | Confirm local data paths, environment packages, and any MATLAB or notebook paths before running experiments. |
| Run | Execute the smallest script or notebook first, then scale to the full experiment once outputs match expectations. |
| Inspect | Compare generated figures, logs, tables, and saved result folders against the intended analysis. |
| Extend | Add new experiments as separate scripts or notebooks with explicit names instead of overwriting existing artifacts. |

## Expected Outputs

- Recreated figures, tables, notebooks, reports, or saved result files from the listed entry points.
- A clear mapping from each experiment command to its generated output location.
- Updated notes when a script depends on local data, private paths, or external software.

## Paper or Reference

No external paper link is currently attached to this project. For now, the code, notebooks, and notes in this repository are the primary reference artifact.

## Citation

If this repository supports academic work, cite the linked paper when available. Otherwise cite the repository version used in your experiment.

```bibtex
@misc{huatai_financial_engineering_artifact_2026,
  title = {{Huatai Financial Engineering}},
  author = {Hik289},
  year = {2026},
  howpublished = {\url{https://github.com/Hik289/huatai-financial-engineering}},
  note = {Research artifact}
}
```

## License

No explicit license file is included yet. Add one before public reuse, redistribution, or package release.

## Reviewer Notes

| Item | Status |
| --- | --- |
| Code | Included in this repository. |
| Data | Expected to be configured locally unless a small fixture is committed. |
| Environment | Base dependencies are listed in the reproduction guide; pin a lockfile for archival release. |
| Results | Store generated artifacts under the existing result, report, log, or output folders. |
