"""
Batch RMSD dataset + conformer archive builder for directory trees like

    sharon_new/
      R/
        outputs/
          0_99/0/0_0_R_gost_1000.out
                  0_0_R_gost_100.out
                  0_0_R_gost_200.out
                  0_0_R_gost_500.out
                  0_0_R_nf.out
          0_99/1/...
          100_199/...
      TS/
        outputs/...

Walks `root` at any depth -- the "0_99"/"100_199" bucket dirs and the
per-index subfolders aren't load-bearing here, only the filenames are (and
indeed the actual naming on disk turns out to skip the "outputs/" level in
at least one sample, which is exactly why this doesn't hardcode the tree
shape). It finds every Q-Chem `.out` file matching

    {idx0}_{idx1}_{system}_{tag}.out

with `tag` in {"nf", "gost_100", "gost_200", "gost_500", "gost_1000"}
(other tags such as "xhcff", and non-.out siblings like .inp/.job/.mol, are
ignored), and for each `system` ("R", "TS", ...) found:

  - loads every matching file as a `Psience.Molecools.Molecule` (mode="qchem")
  - computes RMSD (Eckart-embedded, via `Molecule.get_rmsd`) for
      * every present nf-vs-gost_<level> pair
      * every present adjacent gost_<level>-vs-gost_<level'> pair among
        (100, 200), (200, 500), (500, 1000)
  - writes a long-format RMSD dataset (idx0, idx1, comparison, rmsd_bohr,
    rmsd_angstrom) to "<out>/<system>_rmsd_dataset.pkl" via `pandas.to_pickle`
  - writes the atoms/coords for every loaded structure to
    "<out>/<system>_conformers.npz" as a `McUtils.Scaffolding.NumpyTreeArchive`,
    keyed "<idx0>_<idx1>" -> {"nf": {"atoms":.., "coords":..}, "100": {...}, ...}

Usage:
    python batch_rmsd_dataset.py /path/to/sharon_new --out /path/to/outdir
    python batch_rmsd_dataset.py /path/to/sharon_new --out out --systems R TS
"""

import argparse
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from Psience.Molecools import Molecule
from McUtils.Data import UnitsData
from McUtils.Scaffolding import NumpyTreeArchive

GOST_LEVELS = (100, 200, 500, 1000)
GOST_PAIRS = tuple(zip(GOST_LEVELS[:-1], GOST_LEVELS[1:]))  # (100,200), (200,500), (500,1000)

# FILENAME_RE = re.compile(
#     r"^(?P<idx0>-?\d+)_(?P<idx1>-?\d+)_(?P<system>[^_]+)_(?P<tag>nf|gost_(?:100|200|500|1000))\.out$"
# )
FILENAME_RE = re.compile(
    r"^(?P<idx0>-?\d+)_(?P<idx1>-?\d+)_(?P<system>(([^_]+)|(P_[^_]+)))_(?P<tag>nf|gost_(?:100|200|500|1000))\.out$"
)

BOHR_TO_ANGSTROM = UnitsData.convert("BohrRadius", "Angstroms")


def find_structure_files(root):
    """
    Walk `root` recursively and yield `(system, idx0, idx1, tag, path)` for
    every `.out` file matching `{idx0}_{idx1}_{system}_{tag}.out`. Anything
    that doesn't match (other tags/extensions, stray files) is silently
    skipped.

    :param root: directory to walk
    :type root: str | Path
    :rtype: Iterator[tuple[str, str, str, str, Path]]
    """
    root = Path(root)
    for path in sorted(root.rglob("*.out")):
        m = FILENAME_RE.match(path.name)
        if m:
            yield m["system"], m["idx0"], m["idx1"], m["tag"], path


def discover_systems(root):
    """The distinct `system` labels (e.g. `["R", "TS"]`) found under `root`."""
    return sorted({sys_name for sys_name, *_ in find_structure_files(root)})


def group_by_index(root, system):
    """
    `{(idx0, idx1): {tag: path}}` for every matching file under `root`
    belonging to `system`.
    """
    groups = defaultdict(dict)
    for sys_name, idx0, idx1, tag, path in find_structure_files(root):
        if sys_name == system:
            groups[(idx0, idx1)][tag] = path
    return groups


def _rmsd_both_units(mol_a, mol_b):
    rmsd_bohr = float(mol_a.get_rmsd(mol_b))
    return rmsd_bohr, rmsd_bohr * BOHR_TO_ANGSTROM


def build_system_dataset(root, system, verbose=True):
    """
    Build the RMSD records and conformer tree for one `system` ("R"/"TS"/...)
    found under `root`.

    :param root: directory to walk
    :type root: str | Path
    :param system: the system label to filter to (e.g. "R" or "TS")
    :type system: str
    :param verbose: whether to print per-group progress and any parse/mismatch warnings
    :type verbose: bool
    :return: `(records, conformers)`; `records` is a list of row dicts ready
        for `pandas.DataFrame.from_records`, `conformers` is the nested
        `{"idx0_idx1": {"nf": {"atoms":.., "coords":..}, "100": {...}, ...}}`
        dict ready for `NumpyTreeArchive.from_tree`
    :rtype: tuple[list[dict], dict]
    """
    groups = group_by_index(root, system)

    records = []
    conformers = {}
    n_groups = len(groups)
    for n, ((idx0, idx1), tags) in enumerate(
            sorted(groups.items(), key=lambda kv: (int(kv[0][0]), int(kv[0][1])))
    ):
        if verbose:
            print(f"[{system}] {n + 1}/{n_groups}  {idx0}_{idx1}  ({', '.join(sorted(tags))})")

        mols = {}
        for tag, path in tags.items():
            try:
                mols[tag] = Molecule.from_file(str(path), mode="qchem")
            except Exception as e:
                print(f"  ! failed to parse {path}: {e}")

        conf_entry = {}
        if "nf" in mols:
            conf_entry["nf"] = {"atoms": np.asarray(mols["nf"].atoms), "coords": mols["nf"].coords}
        for level in GOST_LEVELS:
            tag = f"gost_{level}"
            if tag in mols:
                conf_entry[str(level)] = {"atoms": np.asarray(mols[tag].atoms), "coords": mols[tag].coords}
        if conf_entry:
            conformers[f"{idx0}_{idx1}"] = conf_entry

        def add_record(comparison, mol_a, mol_b):
            if len(mol_a.atoms) != len(mol_b.atoms) or tuple(mol_a.atoms) != tuple(mol_b.atoms):
                print(f"  ! {idx0}_{idx1} {comparison}: mismatched atoms, skipping")
                return
            rmsd_bohr, rmsd_ang = _rmsd_both_units(mol_a, mol_b)
            records.append({
                "idx0": int(idx0), "idx1": int(idx1), "comparison": comparison,
                "rmsd_bohr": rmsd_bohr, "rmsd_angstrom": rmsd_ang,
            })

        if "nf" in mols:
            for level in GOST_LEVELS:
                tag = f"gost_{level}"
                if tag in mols:
                    add_record(f"nf_vs_gost{level}", mols["nf"], mols[tag])

        for lo, hi in GOST_PAIRS:
            tag_lo, tag_hi = f"gost_{lo}", f"gost_{hi}"
            if tag_lo in mols and tag_hi in mols:
                add_record(f"gost{lo}_vs_gost{hi}", mols[tag_lo], mols[tag_hi])

    return records, conformers


def build_rmsd_outputs(root, out_dir, systems=None, verbose=True):
    """
    Build and save the RMSD dataset (`<out_dir>/<system>_rmsd_dataset.pkl`,
    a pickled `pandas.DataFrame`) and conformer archive
    (`<out_dir>/<system>_conformers.npz`, a `NumpyTreeArchive`) for each
    `system` in `systems` (autodetected under `root` if not given).

    :param root: root directory to walk (e.g. `.../sharon_new`)
    :type root: str | Path
    :param out_dir: directory to write the `.pkl`/`.npz` outputs into (created if missing)
    :type out_dir: str | Path
    :param systems: system labels to process; autodetected from the filenames under `root` if `None`
    :type systems: Iterable[str] | None
    :param verbose: whether to print progress
    :type verbose: bool
    :return: `{system: (dataframe, conformers_dict)}`
    :rtype: dict[str, tuple[pandas.DataFrame, dict]]
    """
    root = Path(root)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if systems is None:
        systems = discover_systems(root)
        if verbose:
            print(f"discovered systems: {systems}")

    results = {}
    for system in systems:
        records, conformers = build_system_dataset(root, system, verbose=verbose)

        df = pd.DataFrame.from_records(
            records, columns=["idx0", "idx1", "comparison", "rmsd_bohr", "rmsd_angstrom"]
        )
        dataset_path = out_dir / f"{system}_rmsd_dataset.pkl"
        df.to_pickle(dataset_path)

        conformers_path = out_dir / f"{system}_conformers.npz"
        NumpyTreeArchive.from_tree(conformers).save(str(conformers_path))

        if verbose:
            print(f"[{system}] {len(df)} rmsd records, {len(conformers)} conformer groups")
            print(f"[{system}] wrote {dataset_path}")
            print(f"[{system}] wrote {conformers_path}")

        results[system] = (df, conformers)

    return results


# def main():
#     parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
#     parser.add_argument("root", help="root directory to walk (e.g. .../sharon_new)")
#     parser.add_argument("--out", default=".", help="output directory for the .pkl/.npz files (default: cwd)")
#     parser.add_argument("--systems", nargs="*", default=None,
#                          help="system labels to process (default: autodetect, e.g. R TS)")
#     parser.add_argument("--quiet", action="store_true", help="suppress progress output")
#     args = parser.parse_args()
#
#     run(args.root, args.out, systems=args.systems, verbose=not args.quiet)
#
#
# if __name__ == "__main__":
#     main()
