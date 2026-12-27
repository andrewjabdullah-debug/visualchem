"""Claisen rearrangement: one C-C bond forms while a C-O bond breaks, around a ring of six."""

from visualchem import Reaction

rxn = Reaction("C=COCC=C", title="Claisen rearrangement", result="An aldehyde with a new C-C bond.")
rxn.step("The chain curls into a ring of six atoms.")
rxn.arrow(from_="C1=C2 bond", to="C1-C5")
rxn.arrow(from_="C4=C5 bond", to="C3-C4")
rxn.arrow(from_="O1-C3 bond", to="C2-O1")

if __name__ == "__main__":
    print("Products:", rxn.products)
    rxn.animate("claisen.mp4", carbons="lines", show_stereo=True)
