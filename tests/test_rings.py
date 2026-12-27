"""Ring-forming reactions: stereochemistry checked against 3D models, and tidy layouts."""

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from visualchem import ChemistryError, Reaction, layout

from test_stereo import read_from_picture  # isort: skip


def diels_alder(diene, dienophile, ends, pair, **options):
    """``ends`` are the four diene carbons in order; ``pair`` is the dienophile's two."""
    rxn = Reaction(diene, dienophile, **options)
    (a, b, c, d), (x, y) = ends, pair
    rxn.arrow(f"{a}={b}", f"{b}-{c}")
    rxn.arrow(f"{c}={d}", f"{d}-{x}")
    rxn.arrow(f"{x}={y}", f"{y}-{a}")
    return rxn


BUTADIENE = ("C1", "C2", "C3", "C4")
MALEIC = "O=C1C=CC(=O)O1"


def model_3d(rxn):
    """A 3D shape for the product, with atoms in the reaction's own order."""
    mol = rxn.states[-1].to_mol()
    Chem.SanitizeMol(mol)
    full = Chem.AddHs(mol)
    assert AllChem.EmbedMolecule(full, randomSeed=11) == 0
    AllChem.MMFFOptimizeMolecule(full)
    shape = full.GetConformer().GetPositions()
    return {name: shape[i] for i, name in enumerate(rxn.atoms)}


def same_face(xyz, ring, *bonds):
    """Whether substituents, given as (ring atom, substituent), are on one side of a ring."""
    points = np.array([xyz[a] for a in ring])
    normal = np.linalg.svd(points - points.mean(axis=0))[2][-1]
    ways = [np.sign((xyz[b] - xyz[a]) @ normal) for a, b in bonds]
    return len(set(ways)) == 1


@pytest.mark.parametrize("bond, together", [("\\", True), ("/", False)])
def test_dienophile_geometry_carries_into_the_ring(bond, together):
    rxn = diels_alder("C=CC=C", f"COC(=O)/C=C{bond}C(=O)OC", BUTADIENE, ("C7", "C8"))
    ring = ["C1", "C2", "C3", "C4", "C7", "C8"]
    assert same_face(model_3d(rxn), ring, ("C7", "C6"), ("C8", "C9")) is together
    # Trans gives a pair of mirror images; cis gives a product that is its own mirror image.
    assert rxn.racemic is not together


@pytest.mark.parametrize("way", ["endo", "exo"])
def test_endo_and_exo_on_cyclopentadiene(way):
    rxn = diels_alder("C1=CC=CC1", MALEIC, BUTADIENE, ("C7", "C8"))
    if way == "exo":
        rxn.exo()
    xyz = model_3d(rxn)

    def far(a, b):
        return np.linalg.norm(xyz[a] - xyz[b])

    # Endo groups sit under the new C=C. Exo groups are beside the CH2 bridge.
    under = min(far("C6", "C2"), far("C6", "C3")) < far("C6", "C5")
    assert under == (way == "endo")


@pytest.mark.parametrize("way", ["endo", "exo"])
@pytest.mark.parametrize("last", ["/", "\\"])
def test_diene_geometry_carries_into_the_ring(last, way):
    ends = ("C2", "C3", "C4", "C5")
    rxn = getattr(diels_alder(f"C/C=C/C=C{last}C", MALEIC, ends, ("C8", "C9")), way)()
    xyz, ring = model_3d(rxn), ["C2", "C3", "C4", "C5", "C8", "C9"]
    assert same_face(xyz, ring, ("C2", "C1"), ("C5", "C6")) is (last == "/")
    # A methyl that points away from the diene ends up on the same side as an endo group.
    assert same_face(xyz, ring, ("C2", "C1"), ("C9", "C10")) is (way == "endo")


def test_named_endo_group():
    def product(change):
        smiles = "COC(=O)/C=C/C#N"
        return change(diels_alder("C1=CC=CC1", smiles, BUTADIENE, ("C8", "C9"))).products

    ester, nitrile = product(lambda r: r.endo("C7")), product(lambda r: r.endo("C10"))
    assert ester != nitrile
    assert product(lambda r: r.exo("C7")) == nitrile


def test_epoxidation_keeps_the_alkene_geometry():
    for bond, together in (("/", False), ("\\", True)):
        rxn = peracid(f"C/C=C{bond}C")
        cis = rxn.stereo[-1]["C2"] != rxn.stereo[-1]["C3"]
        assert cis is together
        assert rxn.racemic is not together


def peracid(alkene):
    rxn = Reaction(alkene, "CC(=O)OO[H]", title="Epoxidation")
    rxn.arrow("C2=C3", "C3-O3")
    rxn.arrow("O2-O3", "C6-O2")
    rxn.arrow("C6=O1", "O1-H1")
    rxn.arrow("O3-H1", "O3-C2")
    return rxn


def test_unknown_geometry_is_left_open():
    rxn = diels_alder("C=CC=C", "COC(=O)C=CC(=O)OC", BUTADIENE, ("C7", "C8"))
    assert rxn.stereo[-1] == {}
    assert not rxn.racemic


def test_set_stereo_picks_the_mirror_image():
    def rxn():
        return diels_alder("C1=CC=CC1", "C=CC(=O)OC", BUTADIENE, ("C6", "C7"))

    drawn = rxn()
    assert drawn.racemic
    flip = {"R": "S", "S": "R"}
    other = rxn().set_stereo("C7", flip[drawn.stereo[-1]["C7"]])
    assert other.stereo[-1] == {c: flip[label] for c, label in drawn.stereo[-1].items()}
    assert not other.racemic


def test_endo_needs_a_cycloaddition():
    rxn = Reaction("[OH-]", "CBr").arrow("O1", "C1").arrow("C1-Br1", "Br1").endo()
    with pytest.raises(ChemistryError, match="Endo and exo need"):
        rxn.products
    rxn = diels_alder("C=CC=C", "C=CC#N", BUTADIENE, ("C5", "C6")).endo("C1")
    with pytest.raises(ChemistryError, match="Choose from C7"):
        rxn.products


def test_endo_choice_survives_plain_data():
    rxn = diels_alder("C1=CC=CC1", "C=CC(=O)OC", BUTADIENE, ("C6", "C7")).exo("C8")
    assert Reaction.from_dict(rxn.to_dict()).to_dict() == rxn.to_dict()


def claisen():
    rxn = Reaction("C=COCC=C")
    return rxn.arrow("C1=C2", "C1-C5").arrow("C4=C5", "C3-C4").arrow("O1-C3", "C2-O1")


def ring_closing_sn2():
    return Reaction("[O-]CCC[C@H](C)Br").arrow("O1", "C4").arrow("C4-Br1", "Br1")


def bromination():
    rxn = Reaction("C1=CCCCC1", "BrBr")
    rxn.arrow("C1=C2", "C2-Br1").arrow("Br1", "C1").arrow("Br1-Br2", "Br2").step()
    return rxn.arrow("Br2", "C1").arrow("C1-Br1", "Br1")


RINGS = {
    "plain": diels_alder("C=CC=C", "C=C", BUTADIENE, ("C5", "C6")),
    "trans": diels_alder("C=CC=C", "COC(=O)/C=C/C(=O)OC", BUTADIENE, ("C7", "C8")),
    "reversed": diels_alder("C=CC=C", "C=CC#N", BUTADIENE, ("C6", "C5")),
    "cyclopentadiene": diels_alder("C1=CC=CC1", MALEIC, BUTADIENE, ("C7", "C8")),
    "exo": diels_alder("C1=CC=CC1", "C=CC(=O)OC", BUTADIENE, ("C6", "C7")).exo(),
    "substituted": diels_alder("C/C=C/C=C/C", MALEIC, ("C2", "C3", "C4", "C5"), ("C8", "C9")),
    "epoxidation": peracid("C/C=C\\C"),
    "claisen": claisen(),
    "sn2": ring_closing_sn2(),
    "bromination": bromination(),
}


@pytest.mark.parametrize("name", RINGS)
def test_forming_bonds_start_short_and_uncrossed(name):
    rxn = RINGS[name]
    states, steps = rxn._solve()
    first = rxn.positions()[0][:, :2]
    made = steps[0].new_bonds(states[0])
    for a, b in made:
        assert 1.4 < np.linalg.norm(first[a] - first[b]) < 4.3
    joining = [(a, b) for a, b in made if not {a, b} & {c for p in made if p != (a, b) for c in p}]
    if len(joining) == 2:
        one = home(states[0], joining[0][0])
        (a, b), (c, d) = (p if home(states[0], p[0]) == one else p[::-1] for p in joining)
        parallel = np.linalg.norm(first[a] - first[b]) + np.linalg.norm(first[c] - first[d])
        crossed = np.linalg.norm(first[a] - first[d]) + np.linalg.norm(first[c] - first[b])
        assert parallel < crossed
    apart = np.linalg.norm(first[:, None] - first[None], axis=2)
    assert apart[~np.eye(len(first), dtype=bool)].min() > 0.8


def home(state, atom):
    return next(i for i, atoms in enumerate(state.fragments()) if atom in atoms)


@pytest.mark.parametrize("name", RINGS)
def test_ring_pictures_show_the_same_stereo_as_the_model(name):
    rxn = RINGS[name]
    story = layout.Story.of(rxn.states)
    for state, where in zip(rxn.states, rxn.positions()):
        expected = {place: label for place, label in state.stereo().items() if len(place) == 1}
        assert read_from_picture(state, where, story) == expected


def test_bromine_adds_anti():
    rxn = bromination()
    xyz = model_3d(rxn)
    ring = [f"C{n}" for n in range(1, 7)]
    assert not same_face(xyz, ring, ("C1", "Br2"), ("C2", "Br1"))


def test_ring_closing_sn2_inverts_and_is_attacked_from_behind():
    rxn = ring_closing_sn2()
    assert set(rxn.products) == {"[Br-]", "C[C@@H]1CCCO1"}
    first = dict(zip(rxn.atoms, rxn.positions()[0][:, :2]))
    attack, leave = first["O1"] - first["C4"], first["Br1"] - first["C4"]
    assert attack @ leave < 0
