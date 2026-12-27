"""Suzuki coupling: palladium joins two rings in three steps and comes back unchanged."""

from visualchem import Reaction

rxn = Reaction(
    "[Pd]",
    "Brc1ccccc1",
    "Cc1ccc([B-](O)(O)O)cc1",
    title="Suzuki coupling",
    ligands={"Pd1": "L2"},
    result="Palladium is back to Pd(0), ready for the next round.",
)
rxn.step("Oxidative addition: palladium inserts into the C-Br bond.")
rxn.arrow(from_="Pd1 lone pair", to="Pd1-C1")
rxn.arrow(from_="C1-Br1 bond", to="Pd1-Br1")
rxn.step("Transmetalation: the second ring moves from boron to palladium.")
rxn.arrow(from_="C11-B1 bond", to="C11-Pd1")
rxn.arrow(from_="Pd1-Br1 bond", to="Br1")
rxn.step("Reductive elimination: the two rings join and leave.")
rxn.arrow(from_="Pd1-C1 bond", to="C1-C11")
rxn.arrow(from_="Pd1-C11 bond", to="Pd1")

if __name__ == "__main__":
    print("Products:", rxn.products)
    print("Oxidation states:", rxn.oxidation_states)
    rxn.animate("suzuki.mp4", carbons="lines", show_oxidation=True)
