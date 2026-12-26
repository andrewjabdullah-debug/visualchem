import pytest

from visualchem import ChemistryError, Reaction


def sn2(**options):
    rxn = Reaction("[OH-]", "CBr", **options)
    rxn.arrow(from_="O lone pair", to="C")
    rxn.arrow(from_="C-Br bond", to="Br")
    return rxn


def test_sn2_gives_methanol_and_bromide():
    assert set(sn2().products) == {"[Br-]", "CO"}


def test_drawing_hydrogens_does_not_change_the_products():
    assert set(sn2(show_h="C1").products) == {"[Br-]", "CO"}


def test_e2_gives_an_alkene():
    rxn = Reaction("[OH-]", "[H]CC(C)Br")
    rxn.arrow("O1 lone pair", "H1")
    rxn.arrow("H1-C1", "C1-C2")
    rxn.arrow("C2-Br1", "Br1")
    assert set(rxn.products) == {"O", "C=CC", "[Br-]"}


def test_two_step_acyl_substitution():
    rxn = Reaction("[OH-]", "CC(=O)Cl")
    rxn.arrow("O1", "C2")
    rxn.arrow("C2=O2", "O2")
    rxn.step()
    rxn.arrow("O2", "O2-C2")
    rxn.arrow("C2-Cl1", "Cl1")
    assert set(rxn.products) == {"CC(=O)O", "[Cl-]"}


def test_atoms_and_charge_are_conserved():
    states = sn2(show_h="C1").states
    assert len({sum(s.charges) for s in states}) == 1
    electrons = {2 * (sum(s.bonds.values()) + len(s.lone_pairs)) for s in states}
    assert len(electrons) == 1


def test_five_bonds_to_carbon_is_refused():
    rxn = Reaction("[OH-]", "CBr")
    with pytest.raises(ChemistryError, match="10 electrons"):
        rxn.arrow("O1", "C1")
        rxn.products


@pytest.mark.parametrize(
    ("source", "target", "message"),
    [
        ("C1", "O1", "no lone pair"),
        ("O1-C1", "C1", "no O1-C1 bond"),
        ("N1", "C1", "no atom 'N1'"),
        ("C1-Br1", "O1", "either end"),
    ],
)
def test_impossible_arrows_explain_themselves(source, target, message):
    rxn = Reaction("[OH-]", "CBr")
    with pytest.raises(ChemistryError, match=message):
        rxn.arrow(source, target)
        rxn.products


def test_ambiguous_names_list_the_choices():
    with pytest.raises(ChemistryError, match="C1, C2"):
        Reaction("CCBr").arrow("C-Br", "Br")


def test_bad_smiles_and_radicals_are_refused():
    with pytest.raises(ChemistryError, match="Could not read"):
        Reaction("not a molecule")
    with pytest.raises(ChemistryError, match="unpaired"):
        Reaction("[CH3]")


def test_round_trip_through_plain_data():
    import json

    first = sn2(show_h="C1", title="SN2")
    second = Reaction.from_dict(json.loads(json.dumps(first.to_dict())))
    assert second.to_dict() == first.to_dict()


def test_equals_sign_must_match_a_double_bond():
    rxn = Reaction("c1ccccc1", "O=[N+]=O")
    single = next(bond for bond in rxn.bonds if bond.startswith("C1-"))
    rxn.arrow(single.replace("-", "="), "C1-N1")
    with pytest.raises(ChemistryError, match="not a double bond"):
        rxn.products


def test_aromatic_attack_keeps_the_ring():
    rxn = Reaction("c1ccccc1", "O=[N+]=O")
    double = next(bond for bond in rxn.bonds if "=" in bond and "C1" in bond.split("="))
    rxn.arrow(double, "C1-N1")
    rxn.arrow("N1=O1", "O1")
    assert rxn.products == ["O=[N+]([O-])C1C=CC=C[CH+]1"]


def test_stereochemistry_warns():
    with pytest.warns(UserWarning, match="stereochemistry"):
        Reaction("C[C@H](Br)CC")
