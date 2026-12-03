#!/usr/bin/env bash
#
# run_reduction_20261130.sh
#
# Run the preliminary LD-2026B-002 earthshine reduction of 2026-11-30 UT end to end.
#
# Steps, in order, with the names ES_FROM takes (each script's docstring has the details):
#   0. extract_cal       pepsi_extract.py (ES_SAVE_SLICES=1) per-slice ThAr spectra
#      slice_groups      slice_groups.py: fiber group and offset of every slice
#   1. extract           run_extract_all.sh: the 34 science frames and the ThAr/etalon frames
#   2. frame_log         make_frame_log.py: frame inventory -> reduced_local/frame_log.csv
#   3. blaze             make_blaze.py r|b: master flats and blaze functions
#   4. wavecal_global    wavecal_global_search.py: echelle dispersion law from ThAr (red group 0, blue group 3)
#   5. wavecal_echelle   wavecal_echelle.py: per-order cubic ThAr solutions, all groups
#   5b. wavecal_register wavecal_register.py: F1, F3, F4 registered to F2 with the BL spectra
#   5c. wavecal_register_qa  qa_wavecal_register.py: split-half, BL, DL and SKY checks of 5b
#   6. wavecal_check     wavecal_check.py: group lags, order overlaps, ThAr residual plots
#   7. telluric_map      qa_telluric_map.py: BL visit-1/visit-4 telluric map (CD6 windows are set in es_common.py)
#   8. velocity_model    velocity_model_table.py: program velocity model at the header mid-times
#                        (work/velocity_model.csv, copied to reduced_local/)
#   9. products          make_products.py: 1D spectra, DL - SKY, co-adds, SKY - FAR, broad-band ratio
#  10. velocities        measure_velocities.py: solar-line template fits against BL -> velocity tables
#  10b. velocity_global  velocity_global.py: chi^2 stacks over frames/orders/fibers, f_E(t)
#  11. scattered_light   scattered_light.py: per-fiber f_E table and DL - SKY corrected with f_E(t)
#  12. halves            diag_halves.py: readout-half split of the faint-frame offsets
#  13. o2_floor          diag_o2_floor.py: O2 A-band bound on f_E
#  14. qa_plots          qa_plots.py: O2 A-band and broad-band ratio plots, S/N table
#  15. finalize          finalize_frame_log.py: measured S/N into the frame log
# The tracing and slice-offset steps that produced work/traces_<arm>.npz and
# work/slice_shifts_<arm>.npz (pepsi_trace.py, measure_slice_shifts_thar.py) and
# the ThAr line lists in work/linelists/ are inputs here and are not rerun.
#
# Usage:
#   bash run_reduction_20261130.sh
#   ES_FROM=wavecal_register bash run_reduction_20261130.sh    # rerun from step 5b on
#
# Environment:
#   ES_ROOT   reduction folder holding work/ and reduced_local/ (default: two levels above this script)
#   ES_FROM   name of the first step to run (default extract_cal: all steps); the
#             earlier steps' outputs must already be in ES_ROOT
#   ES_RAW    raw science frames (default /mnt/user-data/uploads/20261130/raw)
#   ES_CAL    calibration frames (default /mnt/user-data/uploads/Downloads)
#   ES_SCRIPTS  the program's LD-2026B-002_scripts folder (default /mnt/user-data/uploads/Earthshine/LD-2026B-002_scripts)
#
# Outputs:
#   reduced_local/   all products (see reduced_local/README.md)
#   logs/            console output of every step

set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]:?}")" && pwd)"
ES_ROOT="${ES_ROOT:-$(cd "${HERE:?}/../.." && pwd)}"
export ES_ROOT
ES_RAW="${ES_RAW:-/mnt/user-data/uploads/20261130/raw}"
ES_SCRIPTS="${ES_SCRIPTS:-/mnt/user-data/uploads/Earthshine/LD-2026B-002_scripts}"
STEPS="extract_cal slice_groups extract frame_log blaze wavecal_global wavecal_echelle wavecal_register
       wavecal_register_qa wavecal_check telluric_map velocity_model products velocities velocity_global
       scattered_light halves o2_floor qa_plots finalize"
ES_FROM="${ES_FROM:-extract_cal}"
case " $(echo ${STEPS}) " in
  *" ${ES_FROM} "*) ;;
  *) echo "ES_FROM=${ES_FROM} is not a step name; steps: $(echo ${STEPS})" >&2; exit 2 ;;
esac
RUN=0
# run NAME: succeed for the step named in ES_FROM and every later step, fail for the earlier ones
run() { if [ "${1:?}" = "${ES_FROM:?}" ]; then RUN=1; fi; [ "${RUN}" -eq 1 ]; }

cd "${ES_ROOT:?}"
mkdir -p logs reduced_local work/qa
C="${HERE:?}"
ES_CAL_DIR="${ES_CAL:-/mnt/user-data/uploads/Downloads}"
if run extract_cal; then
  ES_SAVE_SLICES=1 python3 "${C:?}/pepsi_extract.py" r work/extract_cal "${ES_CAL_DIR:?}/pepsir.20261130.019.fits.gz" > logs/extract_cal.log 2>&1
  ES_SAVE_SLICES=1 python3 "${C:?}/pepsi_extract.py" b work/extract_cal "${ES_CAL_DIR:?}/pepsib.20261130.019.fits.gz" >> logs/extract_cal.log 2>&1
fi
if run slice_groups; then
  python3 "${C:?}/slice_groups.py" r work/extract_cal/pepsir.20261130.019.npz > logs/slice_groups_r.log 2>&1
  python3 "${C:?}/slice_groups.py" b work/extract_cal/pepsib.20261130.019.npz > logs/slice_groups_b.log 2>&1
fi
if run extract; then
  bash "${C:?}/run_extract_all.sh" > logs/extract.log 2>&1
fi
if run frame_log; then
  python3 "${C:?}/make_frame_log.py" "${ES_RAW:?}" reduced_local/frame_log.csv > logs/make_frame_log.log 2>&1
fi
if run blaze; then
  for arm in r b; do python3 "${C:?}/make_blaze.py" "${arm:?}"; done > logs/make_blaze.log 2>&1
fi
if run wavecal_global; then
  python3 "${C:?}/wavecal_global_search.py" r work/extract/pepsir.20261130.019.npz 0 100 > logs/wavecal_global_search_r.log 2>&1
  python3 "${C:?}/wavecal_global_search.py" b work/extract/pepsib.20261130.019.npz 3 100 > logs/wavecal_global_search_b.log 2>&1
fi
if run wavecal_echelle; then
  python3 "${C:?}/wavecal_echelle.py" r work/extract/pepsir.20261130.019.npz 13,14,15 > logs/wavecal_echelle_r.log 2>&1
  python3 "${C:?}/wavecal_echelle.py" b work/extract/pepsib.20261130.019.npz 13,14,15 > logs/wavecal_echelle_b.log 2>&1
fi
if run wavecal_register; then
  python3 "${C:?}/wavecal_register.py" r > logs/wavecal_register_r.log 2>&1
  python3 "${C:?}/wavecal_register.py" b > logs/wavecal_register_b.log 2>&1
fi
if run wavecal_register_qa; then
  python3 "${C:?}/qa_wavecal_register.py" reduced_local/qa_wavecal_register.csv > logs/qa_wavecal_register.log 2>&1
fi
if run wavecal_check; then
  python3 "${C:?}/wavecal_check.py" r work/extract/pepsir.20261130.001.npz work/qa/wavecal_check_r.png > logs/wavecal_check_r.log 2>&1
  python3 "${C:?}/wavecal_check.py" b work/extract/pepsib.20261130.001.npz work/qa/wavecal_check_b.png > logs/wavecal_check_b.log 2>&1
fi
if run telluric_map; then
  python3 "${C:?}/qa_telluric_map.py" r 2 work/qa/telluric_map_r.png work/telluric_windows_r.txt > logs/qa_telluric_map.log 2>&1
  python3 "${C:?}/qa_telluric_map.py" b 1 work/qa/telluric_map_b.png work/telluric_windows_b.txt >> logs/qa_telluric_map.log 2>&1
fi
if run velocity_model; then
  python3 "${C:?}/velocity_model_table.py" reduced_local/frame_log.csv "${ES_SCRIPTS:?}" work/velocity_model.csv > logs/velocity_model.log 2>&1
  cp -p work/velocity_model.csv reduced_local/velocity_model.csv   # also read from the products by solar_atlas_fit.py, paper_figures.py
fi
if run products; then
  python3 "${C:?}/make_products.py" reduced_local > logs/make_products.log 2>&1
fi
if run velocities; then
  python3 "${C:?}/measure_velocities.py" reduced_local > logs/measure_velocities.log 2>&1
fi
if run velocity_global; then
  python3 "${C:?}/velocity_global.py" reduced_local > logs/velocity_global.log 2>&1
fi
if run scattered_light; then
  python3 "${C:?}/scattered_light.py" reduced_local > logs/scattered_light.log 2>&1
fi
if run halves; then
  python3 "${C:?}/diag_halves.py" reduced_local/diag_velocity_halves.csv > logs/diag_halves.log 2>&1
fi
if run o2_floor; then
  python3 "${C:?}/diag_o2_floor.py" reduced_local/diag_o2_floor.csv > logs/diag_o2_floor.log 2>&1
fi
if run qa_plots; then
  python3 "${C:?}/qa_plots.py" reduced_local > logs/qa_plots.log 2>&1
fi
if run finalize; then
  python3 "${C:?}/finalize_frame_log.py" reduced_local/frame_log.csv reduced_local > logs/finalize_frame_log.log 2>&1
fi
echo "done (from step ${ES_FROM}): products in ${ES_ROOT:?}/reduced_local"
