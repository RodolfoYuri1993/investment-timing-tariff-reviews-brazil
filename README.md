# Data and code for: *Investing before the reset: Tariff review timing and network investment in Brazilian electricity distribution*

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25539614.svg)](https://doi.org/10.5281/zenodo.25539614)

Rodolfo Yuri de Almeida Fontana (ORCID 0009-0003-9501-2652) and Fernando de Lima Caneppele
Graduate Program in Electrical Engineering (PPGEE), Polytechnic School, University of São Paulo

This repository holds the data, code and results that reproduce every table and figure of the paper.
All data are public and come from the Brazilian electricity regulator (ANEEL) and from IBGE.

## Data sources
| File | Content | Source |
|---|---|---|
| `inputs/PDD_base_PowerBI.xlsx` | Network investment reported in the Distribution Development Plans (PDD), 50 concessionaires, 2019–2025 | ANEEL, PDD dashboard |
| `inputs/dec_anual_x_limite_todas_BR.csv` | Annual DEC (official and total) and DEC limits by utility | ANEEL, continuity indicators |
| `inputs/capex_anual_distribuidoras_BR.csv` | Audited capital expenditure of seven utilities and annual IPCA | Financial statements; IBGE |
| `inputs/evento_revisao.py` | Monthly IPCA index used to deflate values (only the `ipca_m` block is used) | IBGE |
| `calendario_completo.py` | Official calendar of periodic tariff reviews | ANEEL / MME |
| `bmp/raw_bmp/` | Standardised monthly trial balances (BMP), 15 distributors, Jan 2017–Dec 2025 | ANEEL, Central de Informações Econômico-Financeiras (download the .xls files here) |

CSV files use the Brazilian format: separator `;` and decimal comma `,` (read with `sep=';', decimal=','`).

## How to reproduce (run from the repository root)
1. `pip install -r requirements.txt`
2. `python painel.py` – analysis panel (`painel_pdd_completo_BR.csv`, `base_estimacao_BR.csv`)
3. `python estima.py` – main event study (Table 3, Fig. 1)
4. `python empilhado.py` – stacked design
5. `python corte.py` – asset-base cut-off test (Table 4)
6. `python extensoes.py` – types of works and plan execution
7. `python qualidade.py` – service quality, reduced form and IV (Table 5)
8. `python ajustes_orientador.py` – observations by k (Table 2), reference categories, H3 test, no-trim robustness, power, IV with DEC-limit controls
9. `python economia_e_robusto.py` – economic magnitude and imputation estimator
10. `python figuras.py` – Fig. 1 and Fig. 2
11. In `bmp/`: `python le_bmp.py` (reads `raw_bmp/*.xls`), then `python teste_bmp.py`, `python fig_evento_bmp.py` and `python anual_bmp.py` (Table 6 and Fig. 3). `limpa_bmp.py` is imported by these scripts and documents the two data adjustments (sign of EDP São Paulo credits; reclassification entries).

The parsed BMP panel (`bmp/bmp_imobilizado_mensal_BR.csv`) is included, so steps in `bmp/` after `le_bmp.py` run without the raw files.
Results files (`*_BR.csv`) are included for reference.

## Licence
Code: MIT. Data and results: CC BY 4.0. Original ANEEL and IBGE data remain subject to their public terms of use.

## How to cite
Fontana, R. Y. A., & Caneppele, F. L. (2026). Data and code for: Investing before the reset: Tariff review timing and network investment in Brazilian electricity distribution [Dataset]. Zenodo. https://doi.org/10.5281/zenodo.25539614
