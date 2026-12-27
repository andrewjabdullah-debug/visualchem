"""Diels-Alder: cyclopentadiene and maleic anhydride close a ring, endo."""

from visualchem import Reaction

rxn = Reaction(
    "C1=CC=CC1",
    "O=C1C=CC(=O)O1",
    title="Diels-Alder",
    result="Endo: the C=O groups end up on the side away from the CH2 bridge.",
)
rxn.step("Three pairs of electrons move around a ring, all at once.")
rxn.arrow(from_="C1=C2 bond", to="C2-C3")
rxn.arrow(from_="C3=C4 bond", to="C4-C7")
rxn.arrow(from_="C7=C8 bond", to="C8-C1")
# rxn.exo()  # uncomment for the other product

if __name__ == "__main__":
    print("Products:", rxn.products)
    rxn.animate("diels_alder.mp4", carbons="lines", show_stereo=True)
