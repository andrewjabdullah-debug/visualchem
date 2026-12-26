"""Aldol addition in line drawings: an enolate carbon attacks benzaldehyde."""

from visualchem import Reaction

rxn = Reaction(
    "CC(=O)[CH-]C",
    "O=Cc1ccccc1",
    title="Aldol addition",
    result="A new carbon-carbon bond. Adding acid then gives the alcohol.",
)
rxn.step("The enolate carbon attacks the aldehyde.")
rxn.arrow(from_="C3 lone pair", to="C5")
rxn.arrow(from_="C5=O2 bond", to="O2")

if __name__ == "__main__":
    print("Products:", rxn.products)
    rxn.animate("aldol.mp4", carbons="lines")
