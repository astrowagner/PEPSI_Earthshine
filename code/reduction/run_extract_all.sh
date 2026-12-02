#!/usr/bin/env bash
#
# run_extract_all.sh
#
# Extract all LD-2026B-002 science frames and the ThAr and etalon frames of both arms.
#
# Runs pepsi_extract.py on the 17 red and 17 blue raw science frames of
# 2026-11-30 UT and on the CD6/CD3 ThAr (2026-11-29 22:1x UT and 2026-11-30
# 13:14 UT) and etalon (2026-11-29 22:2x UT) frames, writing one .npz per frame.
#
# Usage:
#   bash run_extract_all.sh
#
# Environment:
#   ES_ROOT  reduction folder holding work/ (default: two levels above this script)
#   ES_RAW   folder with the raw science frames (default /mnt/user-data/uploads/20261130/raw)
#   ES_CAL   folder with the ThAr, etalon and traces frames (default /mnt/user-data/uploads/Downloads)
#
# Outputs:
#   work/extract/<frame>.npz
#       Per-frame extraction (see pepsi_extract.py).
#   Standard output
#       One summary line per frame.

set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]:?}")" && pwd)"
cd "${ES_ROOT:-${HERE:?}/../..}"
R="${ES_RAW:-/mnt/user-data/uploads/20261130/raw}"
C="${ES_CAL:-/mnt/user-data/uploads/Downloads}"
python3 "${HERE:?}/pepsi_extract.py" r work/extract "${R:?}"/pepsir.20261130.0*.fits.gz "${C:?}/pepsir.20261130.019.fits.gz" "${C:?}/pepsir.20261129.194.fits.gz" "${C:?}/pepsir.20261129.197.fits.gz"
python3 "${HERE:?}/pepsi_extract.py" b work/extract "${R:?}"/pepsib.20261130.0*.fits.gz "${C:?}/pepsib.20261130.019.fits.gz" "${C:?}/pepsib.20261129.204.fits.gz" "${C:?}/pepsib.20261129.209.fits.gz"
