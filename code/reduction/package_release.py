#!/usr/bin/env python3
"""Zip a release folder and write its SHA256SUMS.

Packs every file of RELEASE_DIR into ZIP_PATH under the top-level folder name
of RELEASE_DIR (directory entries stored, files deflated), skipping the zip
itself, SHA256SUMS and any _to_delete folder, in sorted order so that the
member list is reproducible. Then writes RELEASE_DIR/SHA256SUMS with one
``<sha256>  ./<path>`` line per file of RELEASE_DIR (the zip included,
SHA256SUMS and _to_delete excluded), sorted by path, in the format of
``shasum -a 256`` / ``sha256sum``.

Usage
-----
python3 package_release.py RELEASE_DIR ZIP_NAME

Parameters
----------
RELEASE_DIR : str
    Release folder, e.g. release_build/preliminary_release_1.
ZIP_NAME : str
    File name of the zip, written inside RELEASE_DIR.

Returns
-------
None
    Writes RELEASE_DIR/ZIP_NAME and RELEASE_DIR/SHA256SUMS (both must not
    exist yet; move old versions to a _to_delete folder first) and prints the
    number of members and the zip's SHA-256.
"""
import hashlib
import os
import sys
import zipfile

SKIP_DIRS = {"_to_delete", "__pycache__"}


def sha256(path):
    """Return the SHA-256 hex digest of a file.

    Parameters
    ----------
    path : str
        File to hash.

    Returns
    -------
    str
        Hex digest.
    """
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def walk(root, skip_files):
    """Return the sorted directories and files below root, relative to root.

    Parameters
    ----------
    root : str
        Folder to walk.
    skip_files : set of str
        Relative paths of files to leave out.

    Returns
    -------
    dirs, files : list of str
        Relative directory and file paths (POSIX separators), sorted; folders
        named in SKIP_DIRS and their contents are left out.
    """
    dirs, files = [], []
    for d, sub, fs in os.walk(root):
        sub[:] = sorted(s for s in sub if s not in SKIP_DIRS)
        rel = os.path.relpath(d, root)
        if rel != ".":
            dirs.append(rel.replace(os.sep, "/"))
        for f in sorted(fs):
            r = os.path.normpath(os.path.join(rel, f)).replace(os.sep, "/")
            if r not in skip_files:
                files.append(r)
    return sorted(dirs), sorted(files)


def main(release_dir, zip_name):
    """Write the zip and SHA256SUMS; see the module docstring.

    Parameters
    ----------
    release_dir : str
        Release folder.
    zip_name : str
        Zip file name inside release_dir.
    """
    release_dir = os.path.abspath(release_dir)
    top = os.path.basename(release_dir)
    zpath = os.path.join(release_dir, zip_name)
    spath = os.path.join(release_dir, "SHA256SUMS")
    for p in (zpath, spath):
        if os.path.exists(p):
            sys.exit(f"{p} exists; move it to a _to_delete folder first")
    dirs, files = walk(release_dir, {zip_name, "SHA256SUMS"})
    with zipfile.ZipFile(zpath, "w") as z:
        for d in dirs:
            z.writestr(zipfile.ZipInfo(f"{top}/{d}/"), b"")
        for f in files:
            z.write(os.path.join(release_dir, f), f"{top}/{f}", compress_type=zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(zpath) as z:
        bad = z.testzip()
        if bad is not None:
            sys.exit(f"zip test failed at {bad}")
        n = len(z.namelist())
    _, all_files = walk(release_dir, {"SHA256SUMS"})
    with open(spath, "w") as fh:
        for f in all_files:
            fh.write(f"{sha256(os.path.join(release_dir, f))}  ./{f}\n")
    print(f"{zpath}: {n} members ({len(dirs)} folders, {len(files)} files), sha256 {sha256(zpath)}")
    print(f"{spath}: {len(all_files)} lines")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
