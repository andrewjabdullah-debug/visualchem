"""SN2 at a stereocenter: the attack from behind turns S into R."""

from visualchem import Reaction

rxn = Reaction(
    "[OH-]",
    "C[C@H](Br)CC",  # (S)-2-bromobutane
    title="SN2 inverts a stereocenter",
    show_h="C2",
    result="(S)-2-bromobutane has become (R)-butan-2-ol.",
)
rxn.step("Hydroxide attacks from the side opposite bromide.")
rxn.arrow(from_="O1 lone pair", to="C2")
rxn.arrow(from_="C2-Br1 bond", to="Br1")

if __name__ == "__main__":
    print("Stereo before and after:", rxn.stereo)
    rxn.animate("sn2_inversion.mp4", carbons="lines", show_stereo=True)
