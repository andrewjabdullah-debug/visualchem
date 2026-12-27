"""E2 at two stereocenters: H and Br leave from opposite sides, which decides E or Z."""

from visualchem import Reaction

rxn = Reaction(
    "[OH-]",
    "C[C@]([H])(c1ccccc1)[C@H](C)Br",
    title="E2 decides the alkene",
    result="Only one alkene can form from this starting material.",
)
rxn.step("H and Br leave from opposite sides.")
rxn.arrow(from_="O1 lone pair", to="H1")
rxn.arrow(from_="C2-H1 bond", to="C2-C9")
rxn.arrow(from_="C9-Br1 bond", to="Br1")

if __name__ == "__main__":
    print("Stereo before and after:", rxn.stereo)
    rxn.animate("e2_stereo.mp4", carbons="lines", show_stereo=True)
