"""A peracid turns an alkene into an epoxide. A cis alkene gives a cis epoxide."""

from visualchem import Reaction

rxn = Reaction(
    "C/C=C\\C",
    "CC(=O)OO[H]",
    title="Epoxidation",
    result="Both C-O bonds form on the same face, so cis stays cis.",
)
rxn.step("The peracid hands over one oxygen in a single step.")
rxn.arrow(from_="C2=C3 bond", to="C3-O3")
rxn.arrow(from_="O2-O3 bond", to="C6-O2")
rxn.arrow(from_="C6=O1 bond", to="O1-H1")
rxn.arrow(from_="O3-H1 bond", to="O3-C2")

if __name__ == "__main__":
    print("Products:", rxn.products)
    rxn.animate("epoxidation.mp4", carbons="lines", show_stereo=True)
