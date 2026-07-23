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

The overview figure shows how raw market data can move through factor construction, risk modeling, allocation, optimization, and reporting across the project folders.

## Overview

Huatai Financial Engineering collects several applied financial-engineering workstreams under one repository: Barra-style factor calculation, MATLAB index enhancement, macro industry allocation, and crowding analytics.

## What Is Included

- `Barra因子计算/`: factor exposure and risk-model calculation assets.
- `matlab-指数增强策略/`: MATLAB index-enhancement strategy code.
- `宏观视角下的行业配置/`: macro-driven industry allocation workstream.
- `拥挤度计算代码修正版/`: crowding metric calculation code.
- `行业景气度周频策略/`: weekly industry-prosperity strategy materials.

## Quick Start

1. `git clone git@github.com:Hik289/huatai-financial-engineering.git`
2. Open the folder for the research track you want to run.
3. For Python scripts, create a local environment with `numpy`, `pandas`, `scipy`, `matplotlib`, and `openpyxl`.
4. For MATLAB tracks, add the repository folder to the MATLAB path before running the step scripts.

## Suggested Workflow

1. Start with the smallest runnable script or notebook listed above.
2. Keep raw data paths and credentials outside the repository.
3. Save generated figures, tables, and reports under the existing result folders.
4. When an experiment becomes stable, record the exact data window, parameters, and command used to reproduce it.

## Repository Map

- `assets/readme-figure.png`: README overview figure.
- Project scripts and notebooks: core research entry points.
- Result or report folders: generated artifacts used for analysis and review.

## Paper or Reference

No external paper link is currently attached to this project. For now, the code, notebooks, and notes in this repository are the primary reference artifact.

## License

No explicit license file is included yet. Add one before public reuse, redistribution, or package release.

## Maintenance Notes

- Add a pinned environment file if this project is prepared for external installation.
- Keep large datasets outside Git and document where each script expects them locally.
- Prefer small, named experiment outputs over overwriting shared result files.
