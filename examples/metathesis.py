"""Olefin metathesis: a ruthenium carbene swaps partners with an alkene."""

from visualchem import Reaction

rxn = Reaction(
    "Cl[Ru](Cl)=Cc1ccccc1",
    "C=CC",
    title="Olefin metathesis",
    ligands={"Ru1": "L"},
    result="The two double bonds have swapped halves.",
)
rxn.step("The two double bonds close a ring of four atoms.")
rxn.arrow(from_="Ru1=C1 bond", to="C1-C9")
rxn.arrow(from_="C8=C9 bond", to="C8-Ru1")
rxn.step("The ring opens the other way.")
rxn.arrow(from_="Ru1-C1 bond", to="Ru1-C8")
rxn.arrow(from_="C8-C9 bond", to="C1-C9")

if __name__ == "__main__":
    print("Products:", rxn.products)
    print("Oxidation states:", rxn.oxidation_states)
    rxn.animate("metathesis.mp4", carbons="lines", show_oxidation=True)
