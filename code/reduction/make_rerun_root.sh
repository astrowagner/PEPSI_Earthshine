#!/usr/bin/env bash
#
# make_rerun_root.sh
#
# Prepare a new reduction folder for rerunning the later steps of
# run_reduction_20261130.sh (ES_FROM=wavecal_register or later) from a completed
# reduction folder, without writing to the completed one.
#
# The small inputs of those steps are copied (blaze functions, ThAr solutions and
# searches, slice groups and shifts, traces, ThAr line lists, frame log); the
# extracted spectra (work/extract, 175 MB) are linked, since no later step writes
# there, and their SHA-256 checksums are recorded so that the run can be checked
# afterwards not to have changed them:
#   (cd SRC/work/extract && sha256sum -c DST/work/extract_manifest.sha256)
# Steps before wavecal_register cannot be run in DST (their large inputs are not
# there).
#
# Usage:
#   bash make_rerun_root.sh SRC DST
#
# Arguments:
#   SRC   completed reduction folder (holds work/ and reduced_local/)
#   DST   new reduction folder; must not exist
#
# Outputs:
#   DST/work/        copied inputs, link extract -> SRC/work/extract, extract_manifest.sha256
#   DST/reduced_local/frame_log.csv
#   DST/logs/        empty

set -euo pipefail
SRC="${1:?usage: make_rerun_root.sh SRC DST}"
DST="${2:?usage: make_rerun_root.sh SRC DST}"
SRC="$(cd "${SRC:?}" && pwd)"
[ -d "${SRC:?}/work/extract" ] || { echo "no ${SRC:?}/work/extract" >&2; exit 1; }
[ -e "${DST:?}" ] && { echo "${DST:?} exists; give a new folder" >&2; exit 1; }
mkdir -p "${DST:?}/work/qa" "${DST:?}/reduced_local" "${DST:?}/logs"
for f in blaze_r.npz blaze_b.npz wavecal_r.npz wavecal_b.npz wavecal_search_r.npz wavecal_search_b.npz \
         slice_groups_r.npz slice_groups_b.npz slice_shifts_r.npz slice_shifts_b.npz traces_r.npz traces_b.npz; do
  cp -p "${SRC:?}/work/${f:?}" "${DST:?}/work/${f:?}"
done
cp -pR "${SRC:?}/work/linelists" "${DST:?}/work/linelists"
cp -p "${SRC:?}/reduced_local/frame_log.csv" "${DST:?}/reduced_local/frame_log.csv"
ln -s "${SRC:?}/work/extract" "${DST:?}/work/extract"
( cd "${SRC:?}/work/extract" && sha256sum -- *.npz ) > "${DST:?}/work/extract_manifest.sha256"
echo "prepared ${DST:?} from ${SRC:?}: $(wc -l < "${DST:?}/work/extract_manifest.sha256") linked spectra"
