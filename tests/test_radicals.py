"""Single electrons, fishhook arrows, and molecules that keep out of each other's way."""

import json

import numpy as np
import pytest
from rdkit import Chem

from visualchem import ChemistryError, Reaction, layout


def bromination():
    rxn = Reaction("BrBr", "[H]C(C)(C)C", "BrBr")
    rxn.fishhook("Br1-Br2 bond", "Br1").fishhook("Br1-Br2 bond", "Br2").step()
    rxn.fishhook("Br2 radical", "H1-Br2").fishhook("H1-C1", "H1-Br2").fishhook("H1-C1", "C1")
    rxn.step()
    return rxn.fishhook("C1", "C1-Br3").fishhook("Br3-Br4", "C1-Br3").fishhook("Br3-Br4", "Br4")


def addition():
    rxn = Reaction("[Br]", "C=CC", "[H]Br")
    rxn.fishhook("Br1", "C1-Br1").fishhook("C1=C2", "C1-Br1").fishhook("C1=C2", "C2").step()
    return rxn.fishhook("C2", "C2-H1").fishhook("H1-Br2", "C2-H1").fishhook("H1-Br2", "Br2")


def cyclization():
    rxn = Reaction("[CH2]CCCC=C")
    return rxn.fishhook("C1", "C1-C5").fishhook("C5=C6", "C1-C5").fishhook("C5=C6", "C6")


def scission():
    rxn = Reaction("CC(C)(C)[O]")
    return rxn.fishhook("O1", "C2-O1").fishhook("C1-C2", "C2-O1").fishhook("C1-C2", "C1")


def azo():
    rxn = Reaction("CC(C)(C#N)N=NC(C)(C)C#N")
    rxn.fishhook("C2-N2", "C2").fishhook("C2-N2", "N2-N3")
    return rxn.fishhook("C5-N3", "C5").fishhook("C5-N3", "N2-N3")


def allyl():
    rxn = Reaction("C=C[CH]C")
    return rxn.fishhook("C3", "C2-C3").fishhook("C1=C2", "C2-C3").fishhook("C1=C2", "C1")


CASES = [
    (bromination, ["[Br]", "[Br]", "Br", "CC(C)(C)Br"]),
    (addition, ["CCCBr", "[Br]"]),
    (cyclization, ["[CH2]C1CCCC1"]),
    (scission, ["CC(C)=O", "[CH3]"]),
    (azo, ["C[C](C)C#N", "C[C](C)C#N", "N#N"]),
    (allyl, ["[CH2]C=CC"]),
]


@pytest.mark.parametrize("build, products", CASES, ids=lambda v: getattr(v, "__name__", ""))
def test_products(build, products):
    rxn = build()
    assert sorted(rxn.products) == sorted(Chem.CanonSmiles(p) for p in products)
    for state in rxn.states:
        assert not any(state.charges)
        assert not state.singles.keys() & state.lone_pairs.keys()


@pytest.mark.parametrize("build, _", CASES, ids=lambda v: getattr(v, "__name__", ""))
def test_electrons_are_conserved(build, _):
    def total(state):
        inside = sum(atom.hydrogens for atom in state.atoms) + sum(state.bonds.values())
        return 2 * (inside + len(state.lone_pairs)) + len(state.singles)

    assert len({total(state) for state in build().states}) == 1


def test_half_a_bond_is_refused():
    rxn = Reaction("[Br]", "C=CC").fishhook("Br1", "C1-Br1")
    with pytest.raises(ChemistryError, match="one electron on its own in the Br1-C1 bond"):
        rxn.products
    rxn = Reaction("BrBr").fishhook("Br1-Br2", "Br1")
    with pytest.raises(ChemistryError, match="Fishhooks come in twos"):
        rxn.products


def test_the_wrong_kind_of_arrow_is_explained():
    with pytest.raises(ChemistryError, match="Use rxn.fishhook"):
        Reaction("[CH3]", "[CH3]").arrow("C1", "C2").products
    with pytest.raises(ChemistryError, match="Use rxn.arrow"):
        Reaction("[OH-]", "C=C").fishhook("O1", "C1").products


def test_a_carbene_has_a_lone_pair():
    state = Reaction("Cl[C]Cl", "C=C").states[0]
    assert len(state.pairs_on(1)) == 1
    assert not state.singles


def test_radicals_survive_plain_data():
    data = json.loads(json.dumps(bromination().to_dict()))
    assert Reaction.from_dict(data).to_dict() == data
    assert data["steps"][0]["arrows"][0]["electrons"] == 1
    assert sum(atom["unpaired"] for atom in data["frames"][1]["atoms"]) == 2


@pytest.mark.parametrize("build", [bromination, addition])
def test_molecules_do_not_pass_through_each_other(build):
    rxn = build()
    where = rxn.positions()
    for state, start, end in zip(rxn.states[1:], where, where[1:]):
        swings = layout.detours(state, start, end)
        for t in np.linspace(0, 1, 15):
            xy = layout.between(state, start, end, t, swings)[:, :2]
            groups = state.fragments()
            for i, a in enumerate(groups):
                for b in groups[i + 1 :]:
                    assert np.linalg.norm(xy[a][:, None] - xy[b][None], axis=2).min() > 0.6


def test_fishhooks_meet_in_the_new_bond_and_have_half_a_head():
    from visualchem.drawing import Mechanism

    rxn = addition()
    drawing = Mechanism(rxn, carbons="lines")
    first, second, _ = drawing._paths(0)
    bromine, carbon = (rxn.positions()[0][rxn.atoms.index(n), :2] for n in ("Br1", "C1"))
    for path in (first, second):
        assert np.linalg.norm(path[-1] - (bromine + carbon) / 2) < 0.25
    full = Mechanism(Reaction("[OH-]", "CBr").arrow("O1", "C1").arrow("C1-Br1", "Br1"))
    half = area(drawing.arrows(0, [1.0] * 3)[1]) / drawing.scale**2
    assert 0 < half < 0.8 * area(full.arrows(0, [1.0] * 2)[1]) / full.scale**2


def area(triangle):
    a, b, c = triangle.get_vertices()[:3, :2]
    return abs(np.linalg.det([b - a, c - a])) / 2


def test_single_electrons_are_drawn_even_without_lone_pairs():
    from visualchem.drawing import Mechanism

    rxn = Reaction("[CH3]", "[CH3]").fishhook("C1", "C1-C2").fishhook("C2", "C1-C2")
    hidden = Mechanism(rxn, lone_pairs="none")
    dots = [p for p in hidden.moment(0) if p.get_fill_color().to_hex() == hidden.theme.single]
    dots += [
        p for g in hidden.moment(0) for p in g if p.get_fill_color().to_hex() == hidden.theme.single
    ]
    assert dots
