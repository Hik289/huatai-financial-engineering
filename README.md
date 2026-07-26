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

## Abstract

This repository is a conference-style artifact for factor, risk, allocation, and crowding research tracks. It packages the code and notes needed to inspect the central research question: How can multiple financial-engineering workstreams be organized for reproducible inspection? The emphasis is on transparent entry points, reproducible execution, and clear separation between code, local data, and generated outputs.

## Artifact at a Glance

| Item | Details |
| --- | --- |
| Research question | How can multiple financial-engineering workstreams be organized for reproducible inspection? |
| Primary artifact | Research folders for Barra factors, index enhancement, macro allocation, and crowding. |
| Main entry points | `Barra因子计算/`, `matlab-指数增强策略/`, `宏观视角下的行业配置/` |
| Expected outputs | Factor files, allocation diagnostics, and strategy reports. |

## Repository Structure

| Item | Details |
| --- | --- |
| `Barra因子计算/` | factor exposure and risk-model calculation assets. |
| `matlab-指数增强策略/` | MATLAB index-enhancement strategy code. |
| `宏观视角下的行业配置/` | macro-driven industry allocation workstream. |
| `拥挤度计算代码修正版/` | crowding metric calculation code. |
| `行业景气度周频策略/` | weekly industry-prosperity strategy materials. |

## Reproducibility Protocol

1. `git clone git@github.com:Hik289/huatai-financial-engineering.git`
2. Open the folder for the research track you want to run.
3. For Python scripts, create a local environment with `numpy`, `pandas`, `scipy`, `matplotlib`, and `openpyxl`.
4. For MATLAB tracks, add the repository folder to the MATLAB path before running the step scripts.
5. Record the data window, random seed, software versions, machine type, and exact command used for any full rerun.
6. Store regenerated figures, tables, checkpoints, or reports under the existing result folders instead of overwriting raw inputs.

## Evaluation Protocol

| Step | Reviewer-facing check |
| --- | --- |
| Environment | Confirm the listed runtime or notebook environment starts without modifying tracked files. |
| Minimal run | Execute the smallest entry point before launching longer experiments. |
| Output check | Compare regenerated files with the expected figures, tables, logs, or reports named in this README. |
| Extension check | Add new runs as separate scripts, notebooks, or result folders with explicit names. |

## Expected Results

- The main scripts or notebooks should regenerate the project-specific artifacts listed in **Artifact at a Glance**.
- Outputs should be traceable to a command, parameter setting, and data window.
- Any private data path or machine-specific setting should be documented before sharing the artifact externally.

## Paper or Reference

No external paper link is currently attached to this project. For now, the code, notebooks, and notes in this repository are the primary reference artifact.

## Citation

If this repository supports a paper, cite the paper first and the artifact version second. If no paper is attached, cite the repository snapshot used in the experiment.

```bibtex
@misc{huatai_financial_engineering_artifact_2026,
  title = {{Huatai Financial Engineering}},
  author = {Hik289},
  year = {2026},
  howpublished = {\url{https://github.com/Hik289/huatai-financial-engineering}},
  note = {Conference-style research artifact}
}
```

## License

No explicit license file is included yet. Add one before public reuse, redistribution, or package release.

## Reviewer Checklist

| Claim | How to inspect it |
| --- | --- |
| Code availability | Code and notebooks are present in the repository. |
| Reproducibility | The protocol above gives the expected setup and run order. |
| Result traceability | Generated outputs should live in named result, report, log, or output folders. |
| Extensibility | New experiments should preserve existing artifacts and add clearly named outputs. |
