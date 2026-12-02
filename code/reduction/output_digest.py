#!/usr/bin/env python3
"""Write content digests of a reduction folder's results, to check that a rerun reproduces them.

Digests (SHA-256) are taken of the content, not the files, so that results
can be compared across runs that differ only in file metadata: every CSV
file (its text), every array of every .npz file in work/ (dtype, shape and
bytes; the zip metadata of .npz files changes with every write), and the
data (dtype, shape and bytes) of every HDU of every FITS file in
reduced_local/ (headers are left out, so header-only changes do not count).

Usage
-----
python3 output_digest.py ROOT OUT_TXT

Parameters
----------
ROOT : str
    Reduction folder (holds work/ and reduced_local/).
OUT_TXT : str
    Output list.

Returns
-------
None
    Writes OUT_TXT, one line "<sha256>  <item>" per item sorted by item
    (item = relative path, plus ":<array name>" for .npz arrays or
    ":HDU<i>" for FITS HDUs), and prints the number of items. Compare two
    lists with diff.
"""
import glob
import hashlib
import os
import sys
import numpy as np
from astropy.io import fits


def digest_array(a):
    """Return the SHA-256 of an array's dtype, shape and bytes.

    Parameters
    ----------
    a : ndarray
        Array.

    Returns
    -------
    str
        Hex digest.
    """
    a = np.ascontiguousarray(a)
    h = hashlib.sha256(f"{a.dtype.str}{a.shape}".encode())
    h.update(a.tobytes() if a.dtype != object else repr(a.tolist()).encode())
    return h.hexdigest()


def main(root, out_txt):
    """Digest the results of one folder; see the module docstring.

    Parameters
    ----------
    root : str
        Reduction folder.
    out_txt : str
        Output path.
    """
    items = {}
    for f in sorted(glob.glob(f"{root}/reduced_local/**/*.csv", recursive=True)):
        items[os.path.relpath(f, root)] = hashlib.sha256(open(f, "rb").read()).hexdigest()
    for f in sorted(glob.glob(f"{root}/work/*.npz")):
        with np.load(f, allow_pickle=True) as z:
            for k in sorted(z.files):
                items[f"{os.path.relpath(f, root)}:{k}"] = digest_array(z[k])
    for f in sorted(glob.glob(f"{root}/reduced_local/**/*.fits", recursive=True)):
        with fits.open(f) as hl:
            for i, hdu in enumerate(hl):
                if hdu.data is not None:
                    d = hdu.data
                    items[f"{os.path.relpath(f, root)}:HDU{i}"] = digest_array(np.asarray(d) if not hasattr(d, "columns")
                                                                               else np.asarray(d).view(np.uint8))
    with open(out_txt, "w") as fh:
        for k in sorted(items):
            fh.write(f"{items[k]}  {k}\n")
    print(f"wrote {out_txt}: {len(items)} items")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
