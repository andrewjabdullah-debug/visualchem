"""Transition metals: electron counts, ligands, and the stereochemistry of catalytic steps."""

import json
import runpy
from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolTransforms

from visualchem import ChemistryError, Reaction, layout

EXAMPLES = Path(__file__).parent.parent / "examples"
CASES = {
    "suzuki": ({"Cc1ccc(-c2ccccc2)cc1", "OB(O)O", "[Br-]", "[Pd]"}, [0, 2, 2, 0]),
    "heck": ({"C(=C/c1ccccc1)\\c1ccccc1"}, [2, 2, 2]),
    "buchwald_hartwig": ({"c1ccc(N2CCOCC2)cc1", "[Pd]"}, [2, 2, 2, 0]),
    "metathesis": ({"C/C=C/c1ccccc1"}, [2, 4, 2]),
}


def example(name):
    return runpy.run_path(str(EXAMPLES / f"{name}.py"))["rxn"]


@pytest.mark.parametrize("name", CASES)
def test_catalytic_steps(name):
    products, oxidation = CASES[name]
    rxn = example(name)
    assert {Chem.CanonSmiles(p) for p in products} <= set(rxn.products)
    assert [next(iter(state.values())) for state in rxn.oxidation_states] == oxidation
    assert len({sum(state.charges) for state in rxn.states}) == 1


def test_a_metal_can_hold_18_electrons_and_no_more():
    ligands = "->[Pd](<-P)(<-P)<-P"
    assert Reaction("P" + ligands).states[0].electrons_around(1) == 18
    rxn = Reaction("P" + ligands, "N").arrow("N1", "Pd1")
    with pytest.raises(ChemistryError, match="20 electrons around it, and it can hold 18"):
        rxn.products


def test_neutral_ligands_stay_neutral():
    rxn = Reaction("[Pd]", "CP(C)C", "[C-]#[O+]").arrow("P1", "Pd1").step().arrow("C4", "Pd1")
    last = rxn.states[-1]
    assert last.shown_charges == (0,) * len(last.atoms)
    assert last.oxidation() == {0: 0}
    assert "->" in rxn.products[0]
    # The same complex written out has the same electrons.
    written = Reaction("CP(C)(C)->[Pd]").states[0]
    assert sorted(written.charges) == sorted(rxn.states[1].charges[:5])


def swap(smiles, old, new):
    return Chem.CanonSmiles(smiles.replace(old, new))


def test_oxidative_addition_inverts_or_retains():
    smiles = "CC[C@H](C)Br"
    behind = Reaction("[Pd]", smiles).arrow("Pd1", "C3").arrow("C3-Br1", "Br1")
    assert Chem.CanonSmiles("CC[C@@H](C)[Pd+]") in behind.products
    beside = Reaction("[Pd]", smiles).arrow("Pd1", "Pd1-C3").arrow("C3-Br1", "Pd1-Br1")
    assert beside.products == [swap(smiles, "Br", "[Pd]Br")]


def test_transmetalation_and_reductive_elimination_retain():
    rxn = Reaction("C[Pd]Br", "CC[C@H](C)[B-](O)(O)O")
    rxn.arrow("C4-B1", "C4-Pd1").arrow("Pd1-Br1", "Br1").step()
    rxn.arrow("Pd1-C1", "C1-C4").arrow("Pd1-C4", "Pd1")
    assert Chem.CanonSmiles("CC[C@H](C)[Pd]C") in rxn.states[1].smiles().split(".")
    # With a fluorine to tell the groups apart, whichever way the arrows are written.
    for first, second in (("C1", "C4"), ("C4", "C1")):
        rxn = Reaction("FC[Pd][C@@H](C)CC")
        first, second = first.replace("4", "2"), second.replace("4", "2")
        rxn.arrow(f"Pd1-{first}", "C1-C2").arrow(f"Pd1-{second}", "Pd1")
        assert Chem.CanonSmiles("FC[C@@H](C)CC") in rxn.products


@pytest.mark.parametrize("first", ["@", "@@"])
@pytest.mark.parametrize("second", ["@", "@@"])
def test_hydride_elimination_is_syn(first, second):
    smiles = f"C[C{first}]([H])(c1ccccc1)[C{second}H](C)"
    rxn = Reaction(smiles + "[Pd]Br").arrow("C2-H1", "H1-Pd1").arrow("C9-Pd1", "C2-C9")

    # Turn a 3D model until H and the leaving group line up, then see where the groups point.
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles + "Br"))
    AllChem.EmbedMolecule(mol, randomSeed=7)
    a, ring, hydrogen, b, metal, methyl = mol.GetSubstructMatch(
        Chem.MolFromSmarts("[C;!c](c)([H])[C;!c](Br)[CH3]")
    )
    shape = mol.GetConformer()
    rdMolTransforms.SetDihedralDeg(shape, hydrogen, a, b, metal, 0.0)
    turn = abs(rdMolTransforms.GetDihedralDeg(shape, ring, a, b, methyl))
    assert rxn.stereo[-1] == {"C2=C9": "Z" if turn < 90 else "E"}


def test_groups_about_to_join_sit_side_by_side():
    rxn = (
        Reaction("CP(C)(C)->[Pd](C)(<-P(C)(C)C)CC").arrow("Pd1-C4", "C4-C8").arrow("Pd1-C8", "Pd1")
    )
    where = dict(zip(rxn.atoms, rxn.positions()[0][:, :2]))
    assert np.linalg.norm(where["C4"] - where["C8"]) < 1.9


@pytest.mark.parametrize("name", CASES)
def test_rings_are_not_squashed_on_the_way(name):
    rxn = example(name)
    where = rxn.positions()
    for state, start, end in zip(rxn.states[1:], where, where[1:]):
        middle = layout.Motion(state, start, end).at(0.5)[:, :2]
        for ring in Chem.GetSymmSSSR(state.to_mol()):
            if len(ring) == 6:
                spread = np.linalg.norm(
                    middle[list(ring)] - middle[list(ring)].mean(axis=0), axis=1
                )
                assert spread.min() > 0.8


def test_metals_survive_plain_data():
    data = json.loads(json.dumps(example("suzuki").to_dict()))
    assert Reaction.from_dict(data).to_dict() == data
    assert data["frames"][1]["atoms"][0]["oxidation"] == 2


def test_oxidation_labels_are_optional():
    from visualchem.drawing import Mechanism

    rxn = example("suzuki")
    plain, labelled = Mechanism(rxn), Mechanism(rxn, show_oxidation=True)
    assert len(labelled.moment(0)) == len(plain.moment(0)) + 1
    assert (0,) not in plain.stereo[0]
