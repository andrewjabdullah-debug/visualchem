"""Stereochemistry, checked against RDKit working from the finished picture or a 3D model."""

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem, rdCIPLabeler, rdMolTransforms

from visualchem import ChemistryError, Reaction, layout


def sn2(smiles, centre, leaving, **options):
    rxn = Reaction("[OH-]", smiles, **options)
    rxn.arrow("O1" if "O1" in rxn.atoms else "O", centre)
    rxn.arrow(f"{centre}-{leaving}", leaving)
    return rxn


def read_from_picture(state, where, story):
    """R and S as RDKit reads them from the 2D positions, wedges and dashes alone."""
    mol = Chem.RWMol(state.to_mol())
    for atom in mol.GetAtoms():
        atom.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    wedges = layout.wedges(state, where, story)
    for (centre, other), way in wedges.items():
        order = mol.GetBondBetweenAtoms(centre, other).GetBondType()
        mol.RemoveBond(centre, other)
        mol.AddBond(centre, other, order)  # the narrow end comes first
    for (centre, other), way in wedges.items():
        kind = Chem.BondDir.BEGINWEDGE if way > 0 else Chem.BondDir.BEGINDASH
        mol.GetBondBetweenAtoms(centre, other).SetBondDir(kind)
    flat = Chem.Conformer(mol.GetNumAtoms())
    flat.Set3D(False)
    for i, (x, y, _) in enumerate(where):
        flat.SetAtomPosition(i, (float(x), float(y), 0.0))
    mol.AddConformer(flat)
    Chem.SanitizeMol(mol)
    Chem.AssignChiralTypesFromBondDirs(mol)
    rdCIPLabeler.AssignCIPLabels(mol)
    return {(a.GetIdx(),): a.GetProp("_CIPCode") for a in mol.GetAtoms() if a.HasProp("_CIPCode")}


REACTIONS = [
    sn2("C[C@H](Br)CC", "C2", "Br1"),
    sn2("C[C@@H](Br)CC", "C2", "Br1"),
    sn2("C[C@H](Br)CC", "C2", "Br1", show_h="C2"),
    sn2("C[C@@H](Br)c1ccccc1", "C2", "Br1", show_h="C2"),
    sn2("C[C@H]1CC[C@@H](Br)CC1", "C5", "Br1"),
    sn2("C[C@H]1CC[C@H](Br)CC1", "C5", "Br1", show_h="C5"),
    sn2("C[C@@H]1O[C@H]1C", "C2", "O2"),
    sn2("C[C@@](F)(Br)CC", "C2", "Br1"),
    sn2("OC[C@H](O)[C@@H](Br)C", "C3", "Br1"),
    sn2("C[C@H](N)C(=O)O[C@@H](C)CBr", "C6", "Br1"),
]


@pytest.mark.parametrize("rxn", REACTIONS, ids=lambda r: r.reactants[1])
def test_picture_shows_the_same_stereo_as_the_model(rxn):
    story = layout.Story.of(rxn.states)
    checked = 0
    for state, where in zip(rxn.states, rxn.positions()):
        expected = {place: label for place, label in state.stereo().items() if len(place) == 1}
        assert read_from_picture(state, where, story) == expected
        checked += len(expected)
    assert checked


@pytest.mark.parametrize("rxn", REACTIONS, ids=lambda r: r.reactants[1])
def test_labels_match_the_written_smiles(rxn):
    for state in rxn.states:
        mol = Chem.MolFromSmiles(state.smiles())
        rdCIPLabeler.AssignCIPLabels(mol)
        written = sorted(a.GetProp("_CIPCode") for a in mol.GetAtoms() if a.HasProp("_CIPCode"))
        assert written == sorted(rxn_labels(state))


def rxn_labels(state):
    return [label for place, label in state.stereo().items() if len(place) == 1]


def test_sn2_inverts():
    rxn = sn2("C[C@H](Br)CC", "C2", "Br1")
    assert rxn.stereo == [{"C2": "S"}, {"C2": "R"}]
    assert set(rxn.products) == {"CC[C@@H](C)O", "[Br-]"}


def test_untouched_centres_keep_their_arrangement():
    # The amino acid end of the molecule is far from the reaction.
    rxn = sn2("C[C@H](N)C(=O)O[C@@H](C)CBr", "C6", "Br1")
    assert rxn.stereo[0]["C2"] == rxn.stereo[1]["C2"]


def test_sn1_forgets_and_can_be_chosen():
    def sn1():
        rxn = Reaction("CC[C@](C)(Br)c1ccccc1", "[OH-]")
        rxn.arrow("C3-Br1", "Br1")
        rxn.step()
        rxn.arrow("O1", "C3")
        return rxn

    assert sn1().stereo[1:] == [{}, {}]
    for label in "RS":
        assert sn1().set_stereo("C3", label).stereo[-1] == {"C3": label}


def test_choosing_against_the_arrows_is_refused():
    rxn = sn2("C[C@H](Br)CC", "C2", "Br1").set_stereo("C2", "S")
    with pytest.raises(ChemistryError, match="already make C2 R"):
        rxn.products
    rxn = sn2("CCBr", "C2", "Br1").set_stereo("C2", "S")
    with pytest.raises(ChemistryError, match="not a place that can be S"):
        rxn.products


@pytest.mark.parametrize("first", ["@", "@@"])
@pytest.mark.parametrize("second", ["@", "@@"])
def test_e2_geometry_matches_a_3d_model(first, second):
    smiles = f"C[C{first}]([H])(c1ccccc1)[C{second}H](C)Br"
    rxn = Reaction("[OH-]", smiles)
    rxn.arrow("O1", "H1")
    rxn.arrow("C2-H1", "C2-C9")
    rxn.arrow("C9-Br1", "Br1")

    # Turn a real 3D model until H and Br are opposite, then see where the groups point.
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(mol, randomSeed=7)
    a, ring, hydrogen, b, bromine, methyl = mol.GetSubstructMatch(
        Chem.MolFromSmarts("[C;!c](c)([H])[C;!c](Br)[CH3]")
    )
    shape = mol.GetConformer()
    rdMolTransforms.SetDihedralDeg(shape, hydrogen, a, b, bromine, 180.0)
    turn = abs(rdMolTransforms.GetDihedralDeg(shape, ring, a, b, methyl))
    # Phenyl and methyl are the higher-priority groups at each end.
    assert rxn.stereo[-1] == {"C2=C9": "Z" if turn < 90 else "E"}


def test_double_bond_geometry_is_drawn_and_kept():
    for smiles, label in (("C/C=C/CBr", "E"), ("C/C=C\\CBr", "Z")):
        rxn = sn2(smiles, "C4", "Br1")
        for state, where in zip(rxn.states, rxn.positions()):
            assert state.stereo() == {(2, 3): label}
            c1, c2, c3, c4 = (where[rxn.atoms.index(f"C{n}"), :2] for n in range(1, 5))
            normal = np.array([-(c3 - c2)[1], (c3 - c2)[0]])
            assert (((c1 - c2) @ normal) * ((c4 - c3) @ normal) > 0) == (label == "Z")


def test_stereo_survives_plain_data():
    rxn = Reaction("CC[C+](C)c1ccccc1", "[OH-]")
    rxn.arrow("O1", "C3").set_stereo("C3", "S")
    data = rxn.to_dict()
    assert Reaction.from_dict(data).to_dict() == data
    assert data["frames"][-1]["wedges"]


def test_ring_centres_get_small_letters():
    rxn = sn2("C[C@H]1CC[C@@H](Br)CC1", "C5", "Br1")
    assert rxn.stereo == [{"C2": "s", "C5": "s"}, {"C2": "r", "C5": "r"}]


def test_labels_are_optional():
    from visualchem.drawing import Mechanism

    rxn = sn2("C[C@H](Br)CC", "C2", "Br1")
    plain, labelled = Mechanism(rxn), Mechanism(rxn, show_stereo=True)
    assert len(labelled.moment(0)) == len(plain.moment(0)) + 1
