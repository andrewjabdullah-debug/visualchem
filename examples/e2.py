"""E2: hydroxide removes a proton, and an alkene forms as bromide leaves."""

from visualchem import Reaction

rxn = Reaction(
    "[OH-]",
    "[H]CC(C)Br",
    title="E2 elimination",
    result="Propene, water and bromide.",
)
rxn.step("Three electron pairs move at once.")
rxn.arrow(from_="O1 lone pair", to="H1")
rxn.arrow(from_="H1-C1 bond", to="C1-C2")
rxn.arrow(from_="C2-Br1 bond", to="Br1")

if __name__ == "__main__":
    print("Products:", rxn.products)
    rxn.animate("e2.mp4")
