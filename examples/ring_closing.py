"""An SN2 reaction inside one molecule closes a ring and inverts the carbon it attacks."""

from visualchem import Reaction

rxn = Reaction(
    "[O-]CCC[C@H](C)Br",
    title="Ring-closing SN2",
    result="A five-membered ring, with the attacked carbon inverted.",
)
rxn.step("The oxygen attacks the far end of its own chain.")
rxn.arrow(from_="O1 lone pair", to="C4")
rxn.arrow(from_="C4-Br1 bond", to="Br1")

if __name__ == "__main__":
    print("Products:", rxn.products)
    rxn.animate("ring_closing.mp4", carbons="lines", show_stereo=True)
