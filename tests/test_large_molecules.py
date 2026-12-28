"""Shortened groups, and the eight reactions of the Krebs cycle as a test of longer mechanisms."""

import importlib.util
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem

from visualchem import Reaction
from visualchem.drawing import Mechanism
from visualchem.model import bond_key

FILE = Path(__file__).parent.parent / "examples" / "krebs_steps.py"
spec = importlib.util.spec_from_file_location("krebs_steps", FILE)
krebs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(krebs)

OXALOACETATE = "O=C(C(=O)[O-])CC(=O)[O-]"
CITRATE = "OC(CC(=O)[O-])(CC(=O)[O-])C(=O)[O-]"
ISOCITRATE = "O[C@@H](C(=O)[O-])[C@@H](C(=O)[O-])CC(=O)[O-]"  # (1R,2S)
KETOGLUTARATE = "O=C(C(=O)[O-])CCC(=O)[O-]"
SUCCINYL_COA = "*SC(=O)CCC(=O)[O-]"
SUCCINATE = "[O-]C(=O)CCC(=O)[O-]"
FUMARATE = "[O-]C(=O)/C=C/C(=O)[O-]"
MALATE = "O[C@@H](CC(=O)[O-])C(=O)[O-]"  # S
CYCLE = [
    OXALOACETATE, CITRATE, ISOCITRATE, KETOGLUTARATE,
    SUCCINYL_COA, SUCCINATE, FUMARATE, MALATE, OXALOACETATE,
]  # fmt: skip


def present(state) -> set[str]:
    """Everything there, with acids written as carboxylates, as at body pH."""
    acid = Chem.MolFromSmarts("[CX3](=O)[OX2H1]")
    found = set()
    for text in state.smiles().split("."):
        mol = Chem.MolFromSmiles(text)
        for _, _, oxygen in mol.GetSubstructMatches(acid):
            mol.GetAtomWithIdx(oxygen).SetFormalCharge(-1)
            mol.GetAtomWithIdx(oxygen).SetNumExplicitHs(0)
        # Drop labels on centres that are no longer centres, such as C3 of citrate.
        Chem.SanitizeMol(mol)
        found.add(Chem.CanonSmiles(Chem.MolToSmiles(mol)))
    return found


@pytest.mark.parametrize("number", range(8))
def test_each_step_starts_where_the_last_one_ended(number):
    states = krebs.STEPS[number]().states
    assert Chem.CanonSmiles(CYCLE[number]) in present(states[0])
    assert Chem.CanonSmiles(CYCLE[number + 1]) in present(states[-1])


def test_one_turn_of_the_cycle_gives_the_textbook_yield():
    made = Counter(s for step in krebs.STEPS for s in step().products)
    assert made["O=C=O"] == 2
    # The fourth step makes its NADH by resetting lipoamide, which the caption says.
    assert made[Chem.CanonSmiles("*N1C=CCC(C(N)=O)=C1")] == 2
    assert made[Chem.CanonSmiles("*C(S)CCS")] == 1
    assert made[Chem.CanonSmiles("*P(=O)([O-])OP(=O)([O-])[O-]")] == 1


@pytest.mark.parametrize("step", krebs.STEPS, ids=lambda s: s.__name__)
def test_atoms_of_one_molecule_do_not_overlap(step):
    rxn = step()
    for state, where in zip(rxn.states, rxn.positions()):
        for atoms in state.fragments():
            for i, a in enumerate(atoms):
                for b in atoms[i + 1 :]:
                    if bond_key(a, b) not in state.bonds:
                        assert np.linalg.norm(where[a] - where[b]) > 0.6  # letters would touch


def test_a_star_is_drawn_as_its_name():
    drawing = Mechanism(Reaction("*SC(C)=O", "*O", ligands={"*1": "CoA"}))
    assert [drawing.symbols[0], drawing.symbols[5]] == ["CoA", "R"]
    # The bond stops short of a long name, but the gap stays the usual size above and below it.
    assert drawing._clearance(0, np.array([1.0, 0.0])) > 0.4
    assert drawing._clearance(0, np.array([0.0, 1.0])) < 0.35
