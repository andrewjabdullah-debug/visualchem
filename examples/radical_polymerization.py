"""A growing polystyrene chain adds one more styrene."""

from visualchem import Reaction

rxn = Reaction(
    "C[CH]c1ccccc1",
    "C=Cc1ccccc1",
    title="Radical polymerization of styrene",
    result="The chain is one unit longer, and its end is a radical again.",
)
rxn.step("The radical at the end of the chain adds to a new styrene.")
rxn.fishhook(from_="C2 radical", to="C2-C9")
rxn.fishhook(from_="C9=C10 bond", to="C2-C9")
rxn.fishhook(from_="C9=C10 bond", to="C10")

if __name__ == "__main__":
    print("Products:", rxn.products)
    rxn.animate("radical_polymerization.mp4", carbons="lines")
