"""Heck reaction: the palladium steps that turn styrene into trans-stilbene."""

from visualchem import Reaction

rxn = Reaction(
    "c1ccccc1[Pd]Br",
    "[H]C([H])=Cc1ccccc1",
    title="Heck reaction",
    ligands={"Pd1": "L2"},
    result="The product is trans-stilbene. Base then removes HBr from palladium.",
)
rxn.step("Insertion: the ring and palladium add to the same face of the alkene.")
rxn.arrow(from_="C7=C8 bond", to="C8-Pd1")
rxn.arrow(from_="C6-Pd1 bond", to="C6-C7")
rxn.step("Beta-hydride elimination: H and palladium leave from the same side.")
rxn.arrow(from_="C7-H1 bond", to="H1-Pd1")
rxn.arrow(from_="C8-Pd1 bond", to="C7-C8")

if __name__ == "__main__":
    print("Products:", rxn.products)
    print("Oxidation states:", rxn.oxidation_states)
    rxn.animate("heck.mp4", carbons="lines", show_oxidation=True)
