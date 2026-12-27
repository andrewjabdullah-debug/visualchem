"""A radical chain: light splits bromine, then two steps repeat over and over."""

from visualchem import Reaction

rxn = Reaction(
    "BrBr",
    "[H]C(C)(C)C",
    "BrBr",
    title="Radical bromination",
    result="The new bromine radical goes back to the start of the chain.",
)
rxn.step("Initiation: light splits the Br-Br bond evenly.")
rxn.fishhook(from_="Br1-Br2 bond", to="Br1")
rxn.fishhook(from_="Br1-Br2 bond", to="Br2")
rxn.step("Propagation: a bromine radical takes a hydrogen atom.")
rxn.fishhook(from_="Br2 radical", to="H1-Br2")
rxn.fishhook(from_="H1-C1 bond", to="H1-Br2")
rxn.fishhook(from_="H1-C1 bond", to="C1")
rxn.step("Propagation: the carbon radical takes a bromine atom.")
rxn.fishhook(from_="C1 radical", to="C1-Br3")
rxn.fishhook(from_="Br3-Br4 bond", to="C1-Br3")
rxn.fishhook(from_="Br3-Br4 bond", to="Br4")

if __name__ == "__main__":
    print("Products:", rxn.products)
    rxn.animate("radical_bromination.mp4", carbons="lines")
