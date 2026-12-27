"""Every reaction in the catalogue, checked for its products, stereochemistry and drawing."""

import random

import numpy as np
import pytest
from rdkit import Chem

from visualchem import Reaction, layout
from visualchem.drawing import Mechanism

from catalogue import CATALOGUE, build  # isort: skip
from test_stereo import read_from_picture  # isort: skip

every_reaction = pytest.mark.parametrize("entry", CATALOGUE, ids=lambda e: e[0])


def matches(products, expected):
    """Whether the products are the expected ones. "A|B" accepts either mirror image."""
    left = list(products)
    for text in expected.split():
        found = next((p for p in left if p in map(Chem.CanonSmiles, text.split("|"))), None)
        if found is None:
            return False
        left.remove(found)
    return not left


@every_reaction
def test_products(entry):
    assert matches(build(entry).products, entry[3])


@every_reaction
def test_charge_and_electrons_are_conserved(entry):
    def electrons(state):
        shared = sum(state.bonds.values()) + sum(atom.hydrogens for atom in state.atoms)
        return 2 * (shared + len(state.lone_pairs)) + len(state.singles)

    states = build(entry).states
    assert len({(sum(s.charges), electrons(s)) for s in states}) == 1


def rewritten(entry, seed):
    """The same reaction with every molecule's atoms written in another order."""
    rng, smiles, names = random.Random(seed), [], {}
    before, after = {}, {}
    for text in entry[1].split():
        params = Chem.SmilesParserParams()
        params.removeHs = False
        params.sanitize = False
        mol = Chem.MolFromSmiles(text, params)
        steps = Chem.SanitizeFlags
        Chem.SanitizeMol(mol, steps.SANITIZE_ALL ^ steps.SANITIZE_SETAROMATICITY)
        Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
        order = list(range(mol.GetNumAtoms()))
        rng.shuffle(order)
        mixed = Chem.RenumberAtoms(mol, order)
        smiles.append(
            Chem.MolToSmiles(mixed, canonical=False, rootedAtAtom=rng.randrange(len(order)))
        )
        written = [order[i] for i in mixed.GetPropsAsDict(True, True)["_smilesAtomOutputOrder"]]
        new = {}
        for i in written:
            symbol = mol.GetAtomWithIdx(i).GetSymbol()
            after[symbol] = after.get(symbol, 0) + 1
            new[i] = f"{symbol}{after[symbol]}"
        for i, atom in enumerate(mol.GetAtoms()):
            symbol = atom.GetSymbol()
            before[symbol] = before.get(symbol, 0) + 1
            names[f"{symbol}{before[symbol]}"] = new[i]
    return build(entry, smiles, names)


@every_reaction
def test_the_way_the_input_is_written_does_not_matter(entry):
    if any(c in entry[1] for c in "cno"):
        pytest.skip("lowercase rings are given double bonds by RDKit, which depend on the order")
    for seed in range(3):
        rxn = rewritten(entry, seed)
        assert matches(rxn.products, entry[3]), rxn.reactants


def mirrored(smiles):
    return smiles.replace("@@", "<").replace("@", "@@").replace("<", "@")


@every_reaction
def test_mirror_image_input_gives_mirror_image_products(entry):
    if "@" not in entry[1]:
        pytest.skip("no stereocenters in the input")
    rxn = build(entry, [mirrored(text) for text in entry[1].split()])
    assert matches(rxn.products, mirrored(entry[3]))


@every_reaction
def test_pictures_show_the_same_stereo(entry):
    rxn = build(entry)
    story = layout.Story.of(rxn.states)
    for state, where in zip(rxn.states, rxn.positions()):
        expected = {place: label for place, label in state.stereo().items() if len(place) == 1}
        assert read_from_picture(state, where, story) == expected


@every_reaction
def test_atoms_are_drawn_apart(entry):
    rxn = build(entry)
    for state, where in zip(rxn.states, rxn.positions()):
        apart = np.linalg.norm(where[:, None, :2] - where[None, :, :2], axis=2)
        np.fill_diagonal(apart, 9)
        a, b = np.unravel_index(apart.argmin(), apart.shape)
        assert apart.min() > 0.45, (rxn.atoms[a], rxn.atoms[b])
        for a, b in state.bonds:
            assert 0.6 < apart[a, b] < 1.7, (rxn.atoms[a], rxn.atoms[b])


@every_reaction
def test_every_moment_can_be_drawn(entry):
    rxn = build(entry)
    drawing = Mechanism(rxn, carbons="lines", show_stereo=True, show_oxidation=True)
    for index, step in enumerate(drawing.steps):
        for t in (0, 0.5):
            for piece in drawing.moment(index, t).family_members_with_points():
                assert np.isfinite(piece.points).all()
        for path in drawing._paths(index):
            assert np.isfinite(path).all()
    assert Reaction.from_dict(rxn.to_dict()).to_dict() == rxn.to_dict()
