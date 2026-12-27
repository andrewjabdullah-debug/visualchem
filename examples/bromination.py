"""Bromine adds to an alkene through a three-membered ring, which makes it anti."""

from visualchem import Reaction

rxn = Reaction(
    "C1=CCCCC1",
    "BrBr",
    title="Bromination of cyclohexene",
    result="The two bromines end up on opposite faces (trans).",
)
rxn.step("The alkene attacks bromine and closes a bromonium ring.")
rxn.arrow(from_="C1=C2 bond", to="C2-Br1")
rxn.arrow(from_="Br1 lone pair", to="C1")
rxn.arrow(from_="Br1-Br2 bond", to="Br2")
rxn.step("Bromide opens the ring from the back.")
rxn.arrow(from_="Br2 lone pair", to="C1")
rxn.arrow(from_="C1-Br1 bond", to="Br1")

if __name__ == "__main__":
    print("Products:", rxn.products)
    rxn.animate("bromination.mp4", carbons="lines", show_stereo=True)
