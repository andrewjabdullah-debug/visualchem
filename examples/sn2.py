"""SN2: hydroxide replaces bromide, and the carbon turns inside out."""

from visualchem import Reaction

rxn = Reaction(
    "[OH-]",
    "CBr",
    title="SN2 substitution",
    show_h="C1",
    result="Methanol and bromide. The carbon has turned inside out.",
)
rxn.step("Hydroxide attacks from behind as bromide leaves.")
rxn.arrow(from_="O1 lone pair", to="C1")
rxn.arrow(from_="C1-Br1 bond", to="Br1")

if __name__ == "__main__":
    print("Products:", rxn.products)
    rxn.animate("sn2.mp4")
