"""Buchwald-Hartwig amination: palladium joins a ring to a nitrogen."""

from visualchem import Reaction

rxn = Reaction(
    "c1ccccc1[Pd]Br",
    "[H]N1CCOCC1",
    "CC(C)(C)[O-]",
    title="Buchwald-Hartwig amination",
    ligands={"Pd1": "L"},
    result="A new C-N bond, and Pd(0) goes round again.",
)
rxn.step("The amine binds to palladium.")
rxn.arrow(from_="N1 lone pair", to="Pd1")
rxn.step("Base takes the hydrogen from nitrogen, and bromide leaves.")
rxn.arrow(from_="O2 lone pair", to="H1")
rxn.arrow(from_="N1-H1 bond", to="N1")
rxn.arrow(from_="Pd1-Br1 bond", to="Br1")
rxn.step("Reductive elimination makes the C-N bond.")
rxn.arrow(from_="C6-Pd1 bond", to="C6-N1")
rxn.arrow(from_="N1-Pd1 bond", to="Pd1")

if __name__ == "__main__":
    print("Products:", rxn.products)
    print("Oxidation states:", rxn.oxidation_states)
    rxn.animate("buchwald_hartwig.mp4", carbons="lines", show_oxidation=True)
