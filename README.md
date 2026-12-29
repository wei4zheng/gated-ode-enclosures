# Gated ODE enclosures

Replication materials for *Interval enclosures without trial ranges for liquid time-constant and related gated neural differential equations, with application to extreme-loss warning*.

## Check the published numbers first

Run from the repository root with Python 3.14.6 and UTF-8 I/O. The recorded Windows environment used the exact distributions in [requirements.txt](requirements.txt), including the CUDA 12.8 build of PyTorch. Obtain that build from the PyTorch cu128 wheel index if needed. The remaining packages use the standard Python package index. The timing benchmark uses Windows registry and system calls. The plots request Times New Roman.

```powershell
$env:PYTHONUTF8 = "1"
python src/assemble.py
python src/fig_step.py .
python src/make_figures2.py .
```

These commands use saved results and synthetic examples. They require no market downloads or training. Only load pickle files from a trusted copy. The table reader prints pipe-delimited rows and runs consistency checks. It retains the numerical parts of the original assembly programs, without manuscript templates. Table 1 was transcribed in the paper. The new reader selects its 12 rows from the rounded summary and checks the zero counts against the higher-precision file. The original internal variables T4 and T5 correspond to published Tables 4 and 6. The figure scripts write to `figures/`. Figure 6 separately requires reconstructed data.

**Holdout protocol (Section 6.4).** The final test on EUR, AUD, KRW and INR was run exactly twice. Run 1 filled pre-1999 euro inputs in training periods with the first 1999 record. Run 2 uses neutral features until a market has 60 records. The model inputs use a positive magnitude for the negative tail threshold. The settings and criteria were frozen. Use the second run for all reported test tables and plots. Never tune on these four currencies. The historical `src/final_test.py` and `results/final_new.txt` document the error. Do not rerun the test for routine replication. The corrected producer `src/final_test_r2.py` expects SPLIT=test. Leave SPLIT unset for development.

**Post-test checks (Section 6.4, `checks/`).** A review of this code found two details of the data handling. (i) The standardisation of the logistic regression used early records without labels, one feature of which was filled with a mean over the whole series. `checks/logit_fix.py` first reproduces the archived logistic regression exactly, then recomputes only this model with a neutral tail feature and statistics from labelled training market-days; windows and settings are unchanged, and Table 6 reports these values (`src/assemble.py` reads `checks/logit_fix.json`). (ii) The 60th record of each market was scaled with the first 61 returns. `checks/record59.py` shows that only the euro record of 31 March 1999 enters a training period, with input changes of at most 0.05 standardised units; the networks were not retrained; its development group uses the development splits (to 2012), in which no 60th record reaches a training input. (iii) Robustness: until the euro has 250 records its volatility estimate is initialised with later returns, and the common-shock feature passes this to the other markets. `checks/logit_common_shock.py` sets the euro's contribution to zero on those days and refits only the logistic regression; its mean average precision changes by −0.00003 (at most 0.00012 in a window), and Table 6 keeps the version of (i). (iv) `checks/hist_boot.py` gives the paired block-bootstrap interval for the permuted-history test (for each seed the first 59 input vectors are permuted as a block across the forecast dates of a window, the last vector and the time grid are kept; a permutation can leave a date in place, as for 8 of the 10 542 pairs of date and seed): mean average precision drops by 0.064, 95% interval [0.044, 0.081]; it reads only the archived probabilities. The first three scripts need the panels in `data/` (or `PANEL_DIR`).

## Table and figure index

Bare script names refer to `src/`, bare result names to `results/`. Each table goes through `assemble.py`. Tables 3 and 5 also use `review_numbers.py`. The combined reader checks supporting experiments, so keep all result folders together.

| Item | Computation or renderer | Saved inputs and outputs |
|---|---|---|
| Table 1 · random graphs | network_table.py, network_exact.py | network_table.txt, network_exact.txt |
| Table 2 · random liquid networks | ltc_checks.py A, ltc_table.py, ltc_exact.py | ltc_checks_A.txt, ltc_table.txt, ltc_exact_A.txt, ltc_exact_table.txt. Additional checks use ltc_checks_BC.txt and ltc_checks_C.txt |
| Table 3 · guess and verify | benchmarks/r1.py and benchmarks/supplement/a3_steps.py | benchmarks/r1.json and benchmarks/supplement/a3_steps.json |
| Table 4 · warning ranges | final_test_r2.py, assemble.py function row2 (medians within a model use `torch.median`, the lower of the two middle values; the median over the 12 models uses `numpy.median`) | final_r2.pkl (tot), final_r2.txt |
| Table 5 · trained liquid networks | ltc_warn.py and ltc_warn_job.py for precision, trained/r4.py and trained/supplement/*.py for 120-day widths and decisions | ltc_warn_dev.pkl, trained/part*_*.json and trained/supplement/part*_*.json (72 files, error 0.1 uses suffix _0). trained/extra*.json and trained/r5.json support the accompanying checks |
| Table 6 · precision and loss | final_test_r2.py, final_boot_r2.py for paired uncertainty; checks/logit_fix.py for the logistic-regression row | final_r2.pkl (score), final_r2.txt, final_boot_r2.txt, checks/logit_fix.json |
| Figure 1 · overview | Schematic drawn in Microsoft Visio (see the caption in the paper) | Not generated from data |
| Figure 2 · one step | fig_step.py, gated.py | Synthetic parameters in the script → fig2_step.png |
| Figure 3 · graphs | make_figures2.py, network_table.py, second_order.py, refinement/refine.py and refinement/verify.py | network_table.txt, second_order.txt, refinement/T4.json → fig3_networks.png |
| Figure 4 · liquid networks | make_figures2.py, ltc_exact.py and ltc_checks.py BC | ltc_exact_A.txt, ltc_exact_table.txt, ltc_checks_BC.txt → fig4_ltc.png |
| Figure 5 · trained models | make_figures2.py, final_test_r2.py and Table 5 producers | final_r2.pkl and the 18 part*_0.json files across trained/ and trained/supplement/ → fig5_training.png |
| Figure 6 · warning intervals | make_figures.py, prep_new.py and final_test_r2.py | data/panel_new.npz and final_r2.pkl (window 2, cert, seed 0) → fig6_intervals.png. See figure_facts.txt for numerical checks |

## Obtain the market series

No market files or panels are distributed. [download_data.py](src/download_data.py) lists the official endpoints and series IDs. It checks formats and preserves existing files. On 20 December 2026 the Cboe and Federal Reserve links answered; the EIA server refused scripted requests, so download the daily RCLC2 history from the EIA website in a browser and save it as `data/raw/EIA_RCLC2d.xls`. If a provider changes a link, save its release under the indicated name in `data/raw/`. Use the same vintage for exact comparisons. The paper's currency observations end on 11 December 2026. Live releases can include revisions and later dates. The scripts do not reconstruct a historical vintage automatically.

| Source | Series and required local file |
|---|---|
| [Cboe SPX](https://cdn.cboe.com/api/global/us_indices/daily_prices/SPX_History.csv) and [VIX](https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv) | CBOE_SPX.csv (DATE, SPX) and CBOE_VIX.csv (DATE, CLOSE), MM/DD/YYYY |
| [EIA](https://www.eia.gov/dnav/pet/hist_xls/RCLC2d.xls) | RCLC2 daily WTI futures contract 2, EIA_RCLC2d.xls, Data 1 sheet |
| [Federal Reserve H.10](https://www.federalreserve.gov/datadownload/Choose.aspx?rel=H10) | FRB_H10.zip, full SDMX XML. GBP, JPY, CAD, CHF, EUR, AUD, KRW and INR codes are listed in the downloader |
| [Federal Reserve H.15](https://www.federalreserve.gov/datadownload/Choose.aspx?rel=H15) | FRB_H15.zip, full SDMX XML. RIFLGFCY02_N.B and RIFLGFCY10_N.B |

```powershell
python src/download_data.py
python src/prep.py data/raw data/panel.npz
python src/prep_new.py data/raw data/panel.npz data/panel_new.npz
python src/make_figures.py .
```

The final command evaluates a frozen model. The original plotting script called this image fig3_intervals. This copy uses the published number and omits the obsolete graph panel. The XML reader uses Python's ElementTree because the recorded environment lacked lxml. The download, panel processing and numerical programs were not run during packaging.

## Trace the experiments

Use a separate working copy for regeneration. Producers can overwrite saved results. Text summaries generally capture standard output in UTF-8. The exact-count scripts take an output directory and worker count, for example `python src/network_exact.py results 4` and `python src/ltc_exact.py results 4`. Run ltc_checks.py with A, BC and C separately. Core equations and bounds are in gated.py, network_example.py, second_order.py, enclosure.py and enclosure2.py. The warning experiment also uses nets.py, solver_test.py and design_check.py.

* In `benchmarks/`, run r1.py before r3.py and supplement/a3_steps.py. It creates sample_extrema/ locally. supplement/taylor_fixed.py produces taylor_fixed.json. r2.py and r3.py write the timing and rounding records r2.txt and r3.txt. verify_runs.py also needs the locally regenerated r1.txt.
* For development training, set KAPPA=0.3, BS=256 and LR=0.002 and run `python src/ltc_warn.py . dev plain,cert 0,2,3 3 60`. The archived run combined GPU work and CPU completion via ltc_warn_job.py. See ltc_warn_dev.txt and ltc_warn_dev_cpu.txt. Hardware differences can affect results.
* In `trained/`, check.py produces check.jsonl. r4.py handles the main grid, extra.py adds search diagnostics and supplement/missing_network.py handles network 7. net7_rest.py and rest_error02.py are targeted completion jobs. Preserve the archived partition when checking results. r5.py generates size experiments. collect.py aggregates local intermediate arrays into r5.json and also summarizes r4. Run aggregation only with regenerated arrays present.
* In `refinement/`, examples.py uses benchmarks/r3.txt to build examples.json. compare.py writes T3.json. Run refine.py then verify.py for T4.json. These filenames are experiment identifiers, independent of the published table numbers.

## License

The code is released under the MIT License (see [LICENSE](LICENSE)). The market data are not included; their use is governed by the terms of Cboe, the US Energy Information Administration and the Federal Reserve Board.
