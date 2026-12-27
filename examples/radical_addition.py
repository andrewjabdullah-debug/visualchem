"""HBr adds to an alkene by a radical chain, with bromine on the end carbon."""

from visualchem import Reaction

rxn = Reaction(
    "[Br]",
    "C=CC",
    "[H]Br",
    title="Radical addition of HBr",
    result="Bromine ends up on the end carbon (anti-Markovnikov).",
)
rxn.step("Bromine adds to the end, which leaves the more stable radical.")
rxn.fishhook(from_="Br1 radical", to="C1-Br1")
rxn.fishhook(from_="C1=C2 bond", to="C1-Br1")
rxn.fishhook(from_="C1=C2 bond", to="C2")
rxn.step("The carbon radical takes a hydrogen atom from HBr.")
rxn.fishhook(from_="C2 radical", to="C2-H1")
rxn.fishhook(from_="H1-Br2 bond", to="C2-H1")
rxn.fishhook(from_="H1-Br2 bond", to="Br2")

if __name__ == "__main__":
    print("Products:", rxn.products)
    rxn.animate("radical_addition.mp4", carbons="lines")
