# M2 - repair and validation of notebook 03 (2026-11-03)

*Written for: a reviewer who needs to know exactly what was wrong with `notebooks/03_audit_and_zone3_diagnostics.ipynb`, what was changed, and what evidence shows that nothing scientific changed.*

## The two defects

| Cell | Symptom saved in the notebook | Root cause | Fix |
|---|---|---|---|
| 13 (section 2.5, Chronos-2 vs LightGBM figure) | `SyntaxError: unterminated string literal (detected at line 21)` | The x-axis label `"WAPE(Chronos-2) - WAPE(LightGBM), pp\nDM p (NW lag 0 / 1 / 7): "` was stored with a **real line break** where the `\n` escape sequence was intended, so a one-line string literal spans two source lines. The backslash escape was lost when the cell source was written | One line changed: the line break is replaced by the two characters `\n` |
| 14 (section 2.5, other comparisons) | `NameError: name 'cmp' is not defined` | Pure cascade: cell 14 uses `cmp`, which cell 13 defines; cell 13 never ran | None needed |

All 15 code cells parse (`ast.parse`) after the fix; a scan of every code cell found no other string literal containing a line break. A static analysis of names shows that every cell depends only on setup cell 1, except cell 14 on cell 13 (`cmp`); no name is used before it is defined, so a top-to-bottom run from a clean kernel does not rely on hidden state.

`scripts/run_phase3a.py` said "The notebooks (03, 04) ..."; no notebook 04 exists (not in the working tree or in git), so the docstring now reads "Notebook 03 and the Streamlit app read these tables." The notebook's own title still says "Phase 3A (1/2)" and was not changed.

## Execution evidence (fresh clone, fresh virtual environments)

* Environment (no system site-packages; **no** PyTorch, Chronos-2, LightGBM, statsmodels or Streamlit installed): `pip install -e . matplotlib seaborn ipykernel nbclient nbformat nbconvert` -> NumPy 2.5.4, pandas 2.3.3, SciPy 1.18.1, seaborn 0.13.2, ipykernel 7.4.0, nbconvert 7.17.2, plus matplotlib 3.9.2 (the version of the original run) or 3.11.2 (what an unpinned install resolves to).
* **Before the fix** (clean kernel): cells 0-12 run, cell 13 fails with `SyntaxError`, cell 14 would fail with `NameError`.
* **After the fix, `python -m nbconvert --to notebook --execute --inplace`** with the kernel proven (by a probe notebook printing `sys.executable`) to be the virtual environment's:

| matplotlib | Code cells executed / errors | Cell text and table outputs vs committed | Figures vs committed |
|---|---|---|---|
| 3.9.2 | 15 / 0 | 15 of 15 identical | 6 of 6 notebook images byte-identical; the 6 regenerated `3a_*.png` files pixel-identical (0.000 % differing pixels) |
| 3.11.2 | 15 / 0 | all tables and numbers identical; only an extra `findfont ... semibold` stderr line in cells 5 and 13 | layout differs slightly (image sizes change by a few pixels, up to 44 px in width and 19 px in height), data identical |

* `reports/phase3a/tables/*.csv` were unchanged by the execution (the notebook only reads them).
* **Caveat found during the check:** `python -m jupyter nbconvert --execute` inside a virtual environment ran the notebook with the *system* Python (the `jupyter-nbconvert` on `PATH`). Two early verification runs used that command and are not counted as evidence; the table above comes from `python -m nbconvert`, whose interpreter was checked.

## Before / after comparison of the scientific outputs

Compared cell by cell against the notebook as committed before M2 (`26a18aa`):

* **Cells 1-12 and 15-40** (setup, audit tables, Zone 3 diagnostics, all markdown): text, tables and numbers identical; markdown cells identical. The images are pixel-identical (0.00 % differing pixels, same size).
* **Cell 13**: source changed by the one-line fix; output was an error, now two tables and one figure. **Cell 14**: output was an error, now the 24-row robustness table.
* **Interpretation text in cell 15 was checked against the new outputs** and every number in it holds: mean of zones -0.77 pp, 8 of 8 assumptions; Zone 1 7 of 8 (Diebold-Mariano lag 1 p = 0.054); Zone 2 5 of 8; Zone 3 7 of 8 (lag 7 p = 0.071); day-1-only 8 of 8 in every zone with mean -0.90 pp; Chronos-2 vs seasonal naive 8 of 8 in the mean and Zones 1-2 and 7 of 8 in Zone 3; LightGBM vs seasonal naive 8 of 8 in Zones 1-2 and the mean (-0.88 pp), 0 of 8 in Zone 3 (+0.17 pp).
* **Figure `3a_02_dependence_aware_comparison.png`** was replaced. The committed file appears to come from an earlier draft of the plot: the Diebold-Mariano p-values were printed over the panel titles (overlapping text) and the method labels on the y-axis were missing. The regenerated figure has the same estimates (-0.10, -0.25, -1.96, -0.77 pp), the same intervals and the same p-values (for example 0.042 / 0.054 / 0.012 in Zone 1), with the p-values below each panel and the method labels shown. The other five `3a_*.png` files were regenerated pixel-identical and were **not** replaced.
* The committed notebook now contains the outputs of the matplotlib 3.9.2 run (clean kernel, top to bottom, execution counts 1-15).

## Not covered

Notebooks 01 and 02 were not executed or modified. The Phase 3A script (`run_phase3a.py`) was not re-run. Python versions other than 3.13.0 and operating systems other than Windows 11 were not tested.
