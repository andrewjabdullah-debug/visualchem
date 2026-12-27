"""Unusual molecules that must work, and wrong input that must be refused with a clear message."""

import pytest
from rdkit import Chem

from visualchem import ChemistryError, Reaction
from visualchem.drawing import Mechanism


def build(smiles, arrows):
    rxn = Reaction(*smiles.split())
    for arrow in arrows.split():
        rxn.arrow(*arrow.split(">"))
    return rxn


UNUSUAL = {
    "deuterium marks the stereocenter": (
        "[OH-] C[C@H]([2H])Br",
        "O1>C2 C2-Br1>Br1",
        "C[C@@H]([2H])O [Br-]",
    ),
    "spectator ion": ("[Na+].[OH-] CBr", "O1>C1 C1-Br1>Br1", "CO [Br-] [Na+]"),
    "bare hydride": ("[H-] CC=O", "H1>C2 C2=O1>O1", "CC[O-]"),
    "placeholder group": ("[OH-] *CBr", "O1>C1 C1-Br1>Br1", "*CO [Br-]"),
    "steroid": (
        "[OH-] C[C@]12CC[C@H]3[C@@H](CC=C4C[C@@H](Br)CC[C@]34C)[C@@H]1CC[C@@H]2C(C)=O",
        "O1>C11 C11-Br1>Br1",
        "C[C@]12CC[C@H]3[C@@H](CC=C4C[C@H](O)CC[C@]34C)[C@@H]1CC[C@@H]2C(C)=O [Br-]",
    ),
    "large ring closing": (
        "[O-]CCCCCCCCCCCCC(=O)Cl",
        "O1>C13 C13=O2>O2",
        "[O-]C1(Cl)CCCCCCCCCCCCO1",
    ),
    "cage": ("C12C3C4C1C5C2C3C45", "", "C12C3C4C1C5C2C3C45"),
    "ten electrons on phosphorus": ("ClP(Cl)(Cl)(Cl)Cl", "P1-Cl1>Cl1", "Cl[P+](Cl)(Cl)Cl [Cl-]"),
}


@pytest.mark.parametrize("name", UNUSUAL)
def test_unusual_molecules(name):
    smiles, arrows, expected = UNUSUAL[name]
    rxn = build(smiles, arrows)
    assert sorted(rxn.products) == sorted(map(Chem.CanonSmiles, expected.split()))
    mech = Mechanism(rxn, show_stereo=True)
    for moment in range(len(mech.states)):
        assert len(mech.moment(moment))


REFUSED = {
    "empty input": ("", "", "Give at least one|Could not read"),
    "unclosed ring": ("C1CC", "", "Could not read"),
    "five bonds to carbon": ("[OH-] CBr", "O1>C1", "C1 with 10 electrons"),
    "two bonds to hydrogen": ("[OH-] [H]Cl", "O1>H1", "H1 with 4 electrons"),
    "missing atom": ("CBr", "C9>Br1", "no atom 'C9'"),
    "missing bond": ("CCBr", "C1-Br1>Br1", "no C1-Br1 bond"),
    "no lone pair": ("[NH4+] CBr", "N1>C1", "N1 has no lone pair"),
    "bond used twice": ("CBr", "C1-Br1>Br1 C1-Br1>Br1", "no C1-Br1 bond"),
    "bromine with ten electrons": ("O CCCBr", "O1>O1-Br1", "Br1 with bonds or electrons"),
}


@pytest.mark.parametrize("name", REFUSED)
def test_wrong_input_is_explained(name):
    smiles, arrows, message = REFUSED[name]
    with pytest.raises(ChemistryError, match=message):
        build(smiles, arrows).products  # noqa: B018


def test_empty_smiles_is_refused():
    with pytest.raises(ChemistryError, match="Could not read"):
        Reaction("")


def test_isotopes_are_kept_and_labelled():
    rxn = Reaction("[13CH3]C([2H])Br")
    assert [atom.label for atom in rxn.states[0].atoms] == ["¹³C", "C", "D", "Br"]
    assert rxn.products == [Chem.CanonSmiles("[13CH3]C([2H])Br")]
    assert Reaction.from_dict(rxn.to_dict()).products == rxn.products


@pytest.mark.parametrize(
    "ring, works", [("[H][C@]1(C)CCCC[C@H]1Br", True), ("[H][C@]1(C)CCCC[C@@H]1Br", False)]
)
def test_ring_e2_needs_hydrogen_and_bromine_on_opposite_faces(ring, works):
    # 3D models: the H-C-C-Br angle reaches 174 degrees in the first and only 92 in the second.
    rxn = build(f"[OH-] {ring}", "O1>H1 C1-H1>C1-C7 C7-Br1>Br1")
    if works:
        assert "CC1=CCCCC1" in rxn.products
    else:
        with pytest.raises(ChemistryError, match="opposite faces"):
            rxn.products  # noqa: B018


@pytest.mark.parametrize(
    "oxygen, works", [("[O-][C@@H]1CCCC[C@H]1Br", True), ("[O-][C@@H]1CCCC[C@@H]1Br", False)]
)
def test_epoxide_needs_oxygen_and_bromine_on_opposite_faces(oxygen, works):
    rxn = build(oxygen, "O1>C6 C6-Br1>Br1")
    if works:
        assert len(rxn.products) == 2
    else:
        with pytest.raises(ChemistryError):
            rxn.products  # noqa: B018


def test_written_double_bonds_stay_where_they_are():
    one, two = Reaction("C1=CC=CC=C1"), Reaction("C=1C=CC=CC1")
    assert one.states[0].bonds[0, 1] == 2
    assert two.states[0].bonds[0, 1] == 1
