"""
Compute the RMSD between two molecular structures loaded through
`Psience.Molecools.Molecule`.

Drafted for a one-off comparison of

    /Users/Mark/Downloads/aaa/97_2_R_gost_1000.out
    /Users/Mark/Downloads/aaa/97_2_R_nf.out

both of which are Q-Chem job output files (`.out`), so `Molecule.from_file`
needs an explicit `mode="qchem"` -- the extension isn't in
`Molecule.get_file_format_dispatchers()`, so it can't be auto-detected the
way `.log`/`.fchk`/`.xyz`/etc. can. `mode` defaults to `"qchem"` here but can
be overridden (or set per-file with `mode1`/`mode2`) for other formats.
"""

import numpy as np

from Psience.Molecools import Molecule
from McUtils.Data import UnitsData

def structure_rmsd(
        file1,
        file2,
        mode="qchem",
        mode1=None,
        mode2=None,
        sel=None,
        embed=True,
        embedding_sel=None,
        mass_weighted=False,
        units="BohrRadius",
        load_options=None,
):
    """
    Load two structures as `Molecule` objects and return the RMSD between
    them (after Eckart-embedding onto a common frame by default, via
    `Molecule.get_rmsd`).

    :param file1: path to the first structure file
    :type file1: str
    :param file2: path to the second structure file
    :type file2: str
    :param mode: file format passed to `Molecule.from_file` for both files
        (e.g. `"qchem"`, `"log"`, `"fchk"`, `"xyz"`, ...); ignored for a file
        if `mode1`/`mode2` is given instead
    :type mode: str | None
    :param mode1: format override for `file1`
    :type mode1: str | None
    :param mode2: format override for `file2`
    :type mode2: str | None
    :param sel: atom indices to restrict the RMSD comparison to
    :type sel: Iterable[int] | None
    :param embed: whether to Eckart-embed both structures onto a common
        frame before comparing (translation + rotation only; no reflection)
    :type embed: bool
    :param embedding_sel: atom indices to use for the embedding fit, if
        different from `sel`
    :type embedding_sel: Iterable[int] | None
    :param mass_weighted: whether to mass-weight the displacement before
        computing the RMSD
    :type mass_weighted: bool
    :param units: units to report the RMSD in; anything `McUtils.Data.UnitsData`
        can convert `"BohrRadius"` into (`Molecule.coords`, and hence
        `get_rmsd`, is natively in Bohr), e.g. `"Angstroms"`; pass `None` or
        `"BohrRadius"` to leave it in Bohr
    :type units: str | None
    :param load_options: extra keyword arguments forwarded to `Molecule.from_file`
        for both files (parsing options, `coordinate_filter`, etc.)
    :type load_options: dict | None
    :return: `(rmsd, mol1, mol2)`, the RMSD value and the two loaded `Molecule` objects
    :rtype: tuple[float, Molecule, Molecule]
    """

    load_options = {} if load_options is None else load_options

    mol1 = Molecule.from_file(file1, mode=mode1 if mode1 is not None else mode, **load_options)
    mol2 = Molecule.from_file(file2, mode=mode2 if mode2 is not None else mode, **load_options)

    if len(mol1.atoms) != len(mol2.atoms):
        raise ValueError(
            f"structures have different atom counts ({len(mol1.atoms)} vs {len(mol2.atoms)}); "
            f"can't compute an RMSD between them"
        )
    if tuple(mol1.atoms) != tuple(mol2.atoms):
        raise ValueError(
            f"structures have mismatched atom orderings ({mol1.atoms} vs {mol2.atoms}); "
            f"align/reorder them first (see `Molecule.align_molecule`) or pass `sel`"
        )

    rmsd = mol1.get_rmsd(
        mol2,
        sel=sel,
        embed=embed,
        embedding_sel=embedding_sel,
        mass_weighted=mass_weighted,
    )

    if units is not None and units.lower() not in ("bohrradius", "bohr", "au", "a.u.", "atomicunitoflength"):
        rmsd = rmsd * UnitsData.convert("BohrRadius", units)

    return rmsd, mol1, mol2


if __name__ == "__main__":
    f1 = "/Users/Mark/Downloads/aaa/97_2_R_gost_1000.out"
    f2 = "/Users/Mark/Downloads/aaa/97_2_R_nf.out"

    rmsd_bohr, m1, m2 = structure_rmsd(f1, f2, units="BohrRadius")
    rmsd_ang, _, _ = structure_rmsd(f1, f2, units="Angstroms")

    print(f"{f1}\nvs\n{f2}")
    print(f"RMSD (Eckart-embedded): {rmsd_bohr:.6f} Bohr  =  {rmsd_ang:.6f} Angstrom")
