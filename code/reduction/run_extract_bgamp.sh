#!/usr/bin/env bash
#
# run_extract_bgamp.sh
#
# Re-extract the 34 LD-2026B-002 science frames with the amplifier-wise background.
#
# Runs pepsi_extract.py with ES_BG=amp (background_amp(): clipped means,
# per-amplifier interpolation, full-footprint and BL-light masks) on the 17
# red and 17 blue raw science frames of 2026-11-30 UT, for comparison with
# the median background of work/extract/ (written for the v0.3/v0.4
# comparison, when the median background was the default; since v0.4 the
# amplifier-wise background is the default and run_extract_all.sh writes the
# same extractions to work/extract/). Nothing in work/extract/ is changed.
# Frames whose output already exists are skipped, so an interrupted run can
# be resumed (each extraction needs about 4 GB of memory; run one at a time).
#
# Usage:
#   bash run_extract_bgamp.sh
#
# Environment:
#   ES_ROOT  reduction folder holding work/ (default: two levels above this script)
#   ES_RAW   folder with the raw science frames (default /mnt/user-data/uploads/20261130/raw)
#
# Outputs:
#   work/extract_bgamp/<frame>.npz
#       Per-frame extraction (see pepsi_extract.py), with bg_method = "amp".
#   Standard output
#       One summary line per frame.

set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]:?}")" && pwd)"
cd "${ES_ROOT:-${HERE:?}/../..}"
R="${ES_RAW:-/mnt/user-data/uploads/20261130/raw}"
OUT=work/extract_bgamp
mkdir -p "${OUT:?}"
for arm in r b; do
  todo=()
  for f in "${R:?}"/pepsi${arm:?}.20261130.0*.fits.gz; do
    name="$(basename "${f:?}" .fits.gz)"
    [ -e "${OUT:?}/${name:?}.npz" ] || todo+=("${f:?}")
  done
  if [ "${#todo[@]}" -gt 0 ]; then
    ES_BG=amp python3 "${HERE:?}/pepsi_extract.py" "${arm:?}" "${OUT:?}" "${todo[@]}"
  fi
done
