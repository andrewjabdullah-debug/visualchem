"""Two steps: hydroxide adds to acetyl chloride, then chloride is pushed out."""

from visualchem import Reaction

rxn = Reaction(
    "[OH-]",
    "CC(=O)Cl",
    title="Acyl substitution",
    result="Acetic acid and chloride.",
)
rxn.step("Addition: hydroxide attacks the carbonyl carbon.")
rxn.arrow(from_="O1 lone pair", to="C2")
rxn.arrow(from_="C2=O2 bond", to="O2")
rxn.step("Elimination: the C=O bond re-forms and chloride leaves.")
rxn.arrow(from_="O2 lone pair", to="C2-O2")
rxn.arrow(from_="C2-Cl1 bond", to="Cl1")

if __name__ == "__main__":
    print("Products:", rxn.products)
    rxn.animate("acyl_substitution.mp4")
