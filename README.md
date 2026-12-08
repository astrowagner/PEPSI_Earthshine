# PEPSI_Earthshine

Reduction and analysis code for LBT/PEPSI observations of earthshine (program
LD-2026B-002, PI K. Wagner). The first night is 2026 November 30 UT: PEPSI D100 mode
(R ~ 250,000), cross dispersers CD3 (blue, 4746-5411 A) and CD6 (red, 7402-9069 A),
with bright-limb (BL), dark-limb (DL), off-limb sky (SKY) and dark-sky (FAR) pointings.

The code goes from raw PEPSI frames to the earthshine spectrum: detector processing,
image-slicer tracing and a ThAr-based assignment of slices to fiber images, extraction,
blaze, echelle wavelength calibration, telluric mapping, differential products
(DL - SKY, co-adds, broad-band ratio), solar-line velocities against the bright limb and
against solar flux atlases, the earthshine fraction and the residual scattered-light
correction. **Status: preliminary (reduction v0.5: amplifier-wise scattered-light
background since v0.4; fibers F1, F3 and F4 registered to F2 with the bright-limb spectra
since v0.5; earthshine spectrum by the method of Turnbull et al. 2006 since 2026 December
2).** No data are included.

## Layout

```
code/reduction/   all scripts (each documents its method, inputs and outputs in its docstring)
```

Running the scripts creates `work/`, `reduced_local/`, `logs/` and `plots_local/` next to
`code/` (ignored by git).

## Requirements

Python 3.10 or later with NumPy, SciPy, Astropy and Matplotlib; `earth_moon_views.py` also needs `global-land-mask` (`requirements.txt`).

## Running the Reduction

```bash
export ES_ROOT=/path/to/work/folder          # gets work/, reduced_local/, logs/ (default: the repository root)
export ES_RAW=/path/to/20261130/raw           # raw science frames
export ES_CAL=/path/to/20261130/calib         # ThAr, etalon and lamp ("traces") frames
export ES_SCRIPTS=/path/to/LD-2026B-002_scripts   # the program's own scripts (velocity model; not in this repository)
bash code/reduction/run_reduction_20261130.sh
```

`run_reduction_20261130.sh` lists and runs the steps in order: per-slice ThAr extraction
and `slice_groups.py`, `run_extract_all.sh`, `make_frame_log.py`, `make_blaze.py`,
`wavecal_global_search.py`, `wavecal_echelle.py`, `wavecal_register.py` (fiber
registration) and `qa_wavecal_register.py` (its checks on independent frames),
`wavecal_check.py`,
`qa_telluric_map.py`, `velocity_model_table.py`, `make_products.py`,
`measure_velocities.py`, `velocity_global.py`, `scattered_light.py`, `diag_halves.py`,
`diag_o2_floor.py`, `qa_plots.py` and `finalize_frame_log.py`. The tracing and slice-offset
products (`work/traces_<arm>.npz`, `work/slice_shifts_<arm>.npz`, from `pepsi_trace.py`
and `measure_slice_shifts_thar.py`) and the ThAr line list (`work/linelists/`) are inputs
to the run. `ES_FROM=<step>` starts the run at a named step; `make_rerun_root.sh`
prepares a new folder for such a rerun from a finished one, and `output_digest.py` lists
content checksums with which two runs can be compared.

## Further Analysis and Figures

| Script | Purpose |
| --- | --- |
| `solar_atlas_fit.py` | Absolute velocities from fits to the IAG (Reiners et al. 2016) and Kurucz 2005 solar flux atlases (atlas files passed as arguments) |
| `velocity_model_check.py` | Independent recomputation of the velocity model from light-path rates (astropy ephemeris) |
| `fiber_identity.py` | Per-fiber flux table used to identify target and sky fibers |
| `share_o2_velocity_figs.py` | Cleaned O2 A band figure and velocity-shift figures with their data tables |
| `share_full_spectrum.py` | Full-spectrum two-panel figures for all orders of both arms, the four-panel blue/red figure and a CSV of exactly its plotted values |
| `earth_moon_views.py` | Rendered views of the Earth seen from the Moon and of the Moon seen from LBT at the start, middle and end of the sequence (needs `global-land-mask`) |
| `turnbull_earthshine.py` | Earthshine spectrum by the method of Turnbull et al. (2006): f per fiber image from the solar-line earthshine fraction, E = (DL - SKY) - (f - 1)(SKY - FAR) and E/BL for the target fibers |
| `turnbull_velocities.py` | Solar-line velocity of the Turnbull earthshine spectrum against the bright limb |
| `diag_turnbull_sim.py`, `diag_band_median_bias.py` | Simulations of the Turnbull velocity test; noise bias of median band levels |
| `paper_figures.py`, `paper_tables.py` | Figures and tables of the draft manuscript |
| `plot_turnbull_es.py`, `paper_turnbull_figs.py`, `paper_tables_turnbull.py`, `paper_numbers_turnbull.py` | Figures, velocity table and quoted numbers of the Turnbull earthshine spectrum |
| `snr_summary.py` | S/N summary of the products |
| `diag_cr_blue.py` | Cosmic-ray replacement test on the bright frames |
| `diag_background.py`, `run_extract_bgamp.sh` | Comparison of two scattered-light background models |
| `fig_o2_perpixel.py` | O2 A band figure at the native sampling, with the S/N of ES per pixel |
| `diag_far_sky.py`, `diag_error_budget.py` | Noise and level of the far-sky frame; error of the mean ES with the shared SKY and FAR frames counted once, checked by Monte Carlo |
| `diag_sky_model.py`, `diag_sky_telluric.py` | Tests of a SKY model built on BL, with telluric and solar line-depth terms |
| `diag_fixed_pattern.py` | Search for a fixed row pattern in SKY/BL |
| `diag_optimal_extraction.py` | Expected S/N gain of optimal extraction on one DL and one SKY frame |
| `diag_background_2d.py` | A smooth 2D scattered-light model compared with the amplifier-wise background on the FAR, SKY, DL and BL frames |
| `compare_versions.py`, `compare_figure_data.py` | Comparison of two reductions and of two versions of the full-spectrum figure data |
| `package_release.py` | Zip and checksums of a preliminary release |
| `quicklook_*.py` | Quick looks made during the night |

## Conventions

Wavelengths are in vacuum and in the LBT (topocentric) frame; velocities are in m/s,
positive = redshift. Fiber images are labeled F1-F4 in their order across an order on
the red detector (the blue detector is mirrored).
