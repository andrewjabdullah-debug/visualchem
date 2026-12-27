"""A radical bites its own chain and closes a five-membered ring."""

from visualchem import Reaction

rxn = Reaction(
    "[CH2]CCCC=C",
    title="Radical cyclization",
    result="Five-membered rings usually close faster than six (5-exo).",
)
rxn.step("The radical adds to the double bond at the other end.")
rxn.fishhook(from_="C1 radical", to="C1-C5")
rxn.fishhook(from_="C5=C6 bond", to="C1-C5")
rxn.fishhook(from_="C5=C6 bond", to="C6")

if __name__ == "__main__":
    print("Products:", rxn.products)
    rxn.animate("radical_cyclization.mp4", carbons="lines")
