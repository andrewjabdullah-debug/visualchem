"""The eight steps of the citric acid (Krebs) cycle as curved-arrow mechanisms.

``*`` in the SMILES is the part of a large molecule that only watches, such as coenzyme A.
``Enz`` stands for whichever side chain of the enzyme gives or takes the H+.
krebs_cycle.py plays these one after another, with a map of the cycle in between.
"""

from visualchem import Reaction

NAD = "*[N+]1=CC(C(N)=O)=CC=C1"
FLAVIN = "CC1=CC2=C(C=C1C)N(*)C1=NC(=O)NC(=O)C1=N2"


def citrate_synthase() -> Reaction:
    rxn = Reaction(
        "*[O-]",
        "[H]CC(=O)S*",
        "O=C(C(=O)[O-])CC(=O)[O-]",
        "[H]O",
        title="1. Citrate synthase",
        ligands={"*1": "Enz", "*2": "CoA"},
        result="Citrate, six carbons. Its new acid group then loses H\u207a.",
    )
    rxn.step("The enzyme takes H\u207a from acetyl-CoA, which becomes an enolate.")
    rxn.arrow("O1 lone pair", "H1")
    rxn.arrow("H1-C1 bond", "C1-C2")
    rxn.arrow("C2=O2 bond", "O2")
    rxn.step("The enolate attacks the ketone of oxaloacetate: 2 + 4 carbons make 6.")
    rxn.arrow("O2 lone pair", "O2-C2")
    rxn.arrow("C1=C2 bond", "C1-C3")
    rxn.arrow("C3=O3 bond", "O3-H1")
    rxn.arrow("H1-O1 bond", "O1")
    rxn.set_stereo("C3", "S")
    rxn.step("Water attacks the thioester.")
    rxn.arrow("O1 lone pair", "H2")
    rxn.arrow("H2-O8 bond", "O8-C2")
    rxn.arrow("C2=O2 bond", "O2")
    rxn.step("Coenzyme A leaves, which makes this step hard to reverse.")
    rxn.arrow("O2 lone pair", "O2-C2")
    rxn.arrow("C2-S1 bond", "S1-H2")
    rxn.arrow("H2-O1 bond", "O1")
    return rxn


def aconitase() -> Reaction:
    rxn = Reaction(
        "*[O-]",
        "[H]C(C(=O)[O-])C(O)(CC(=O)[O-])C(=O)[O-]",
        "[H]O*",
        title="2. Aconitase",
        ligands={"*1": "Enz", "*2": "Enz"},
        result="Isocitrate: the OH has moved to the next carbon.",
    )
    rxn.step("The enzyme takes H\u207a from one CH\u2082 of citrate.")
    rxn.arrow("O1 lone pair", "H1")
    rxn.arrow("H1-C1 bond", "C1-C2")
    rxn.arrow("C2=O2 bond", "O2")
    rxn.step("The OH leaves as water, giving cis-aconitate.")
    rxn.arrow("O2 lone pair", "O2-C2")
    rxn.arrow("C1=C2 bond", "C1-C3")
    rxn.arrow("C3-O4 bond", "O4-H2")
    rxn.arrow("H2-O9 bond", "O9")
    rxn.set_stereo("C1=C3", "Z")
    rxn.step("Water adds back, this time to the next carbon over.")
    rxn.arrow("O9 lone pair", "H2")
    rxn.arrow("H2-O4 bond", "O4-C1")
    rxn.arrow("C1=C3 bond", "C3-C6")
    rxn.arrow("C6=O7 bond", "O7")
    rxn.set_stereo("C1", "R")
    rxn.step("The enzyme gives the H\u207a back.")
    rxn.arrow("O7 lone pair", "O7-C6")
    rxn.arrow("C3=C6 bond", "C3-H1")
    rxn.arrow("H1-O1 bond", "O1")
    rxn.set_stereo("C3", "S")
    return rxn


def isocitrate_dehydrogenase() -> Reaction:
    rxn = Reaction(
        "*[O-]",
        "[H]O[C@@]([H])(C(=O)[O-])[C@@H](C(=O)[O-])CC(=O)[O-]",
        NAD,
        title="3. Isocitrate dehydrogenase",
        ligands={"*1": "Enz", "*2": "R"},
        result="\u03b1-Ketoglutarate, five carbons. First NADH, first CO\u2082.",
    )
    rxn.step("Oxidation: a hydride (H with two electrons) moves to NAD\u207a.")
    rxn.arrow("O1 lone pair", "H1")
    rxn.arrow("H1-O2 bond", "O2-C1")
    rxn.arrow("C1-H2 bond", "H2-C10")
    rxn.arrow("C10=C8 bond", "C8-C7")
    rxn.arrow("C7=N1 bond", "N1")
    rxn.step("The ketone next door lets a carboxylate leave as CO\u2082.")
    rxn.arrow("O6 lone pair", "O6-C4")
    rxn.arrow("C4-C3 bond", "C3-C1")
    rxn.arrow("C1=O2 bond", "O2")
    rxn.step("The enolate picks up H\u207a.")
    rxn.arrow("O2 lone pair", "O2-C1")
    rxn.arrow("C1=C3 bond", "C3-H1")
    rxn.arrow("H1-O1 bond", "O1")
    return rxn


def ketoglutarate_dehydrogenase() -> Reaction:
    rxn = Reaction(
        "CC1=C(*)S[C-]=[N+]1*",
        "O=C(C(=O)[O-])CCC(=O)[O-]",
        "*C1CCSS1",
        "[H]O*",
        "[H]S*",
        title="4. \u03b1-Ketoglutarate dehydrogenase complex",
        ligands={"*1": "R", "*2": "R", "*3": "R", "*4": "Enz", "*5": "CoA"},
        result="Succinyl-CoA. NAD\u207a then resets the disulfide: second NADH.",
    )
    rxn.step("Thiamine diphosphate, made from vitamin B1, attacks the ketone.")
    rxn.arrow("C4 lone pair", "C5")
    rxn.arrow("C5=O1 bond", "O1-H1")
    rxn.arrow("H1-O6 bond", "O6")
    rxn.step("A carboxylate leaves as CO\u2082, with its electrons parked on thiamine.")
    rxn.arrow("O3 lone pair", "O3-C6")
    rxn.arrow("C6-C5 bond", "C5-C4")
    rxn.arrow("C4=N1 bond", "N1")
    rxn.step("Lipoamide takes the four-carbon piece. Its S-S bond breaks.")
    rxn.arrow("N1 lone pair", "N1-C4")
    rxn.arrow("C4=C5 bond", "C5-S2")
    rxn.arrow("S2-S3 bond", "S3")
    rxn.step("Thiamine leaves unchanged.")
    rxn.arrow("O6 lone pair", "H1")
    rxn.arrow("H1-O1 bond", "O1-C5")
    rxn.arrow("C5-C4 bond", "C4")
    rxn.step("The other sulfur picks up H\u207a.")
    rxn.arrow("S3 lone pair", "H1")
    rxn.arrow("H1-O6 bond", "O6")
    rxn.step("Coenzyme A attacks the thioester.")
    rxn.arrow("O6 lone pair", "H2")
    rxn.arrow("H2-S4 bond", "S4-C5")
    rxn.arrow("C5=O1 bond", "O1")
    rxn.step("Lipoamide leaves with two SH groups.")
    rxn.arrow("O1 lone pair", "O1-C5")
    rxn.arrow("C5-S2 bond", "S2-H2")
    rxn.arrow("H2-O6 bond", "O6")
    return rxn


def succinyl_coa_synthetase() -> Reaction:
    rxn = Reaction(
        "[H]OP(=O)([O-])[O-]",
        "*SC(=O)CCC(=O)[O-]",
        "*C1=CN=CN1",
        "*P(=O)([O-])[O-]",
        title="5. Succinyl-CoA synthetase",
        ligands={"*1": "CoA", "*2": "Enz", "*3": "GMP"},
        result="Succinate, and one GTP. Some tissues make ATP here instead.",
    )
    rxn.step("Phosphate attacks the thioester.")
    rxn.arrow("O3 lone pair", "C1")
    rxn.arrow("C1=O5 bond", "O5")
    rxn.step("Coenzyme A leaves.")
    rxn.arrow("O5 lone pair", "O5-C1")
    rxn.arrow("C1-S1 bond", "S1-H1")
    rxn.arrow("H1-O1 bond", "O1")
    rxn.step("A histidine of the enzyme takes the phosphate and frees succinate.")
    rxn.arrow("N1 lone pair", "P1")
    rxn.arrow("P1-O3 bond", "O3")
    rxn.step("GDP (drawn as GMP plus its last phosphate) takes it from there.")
    rxn.arrow("O9 lone pair", "P1")
    rxn.arrow("P1-N1 bond", "N1")
    return rxn


def succinate_dehydrogenase() -> Reaction:
    rxn = Reaction(
        "*[O-]",
        "[H]C(C(=O)[O-])C([H])C(=O)[O-]",
        FLAVIN,
        title="6. Succinate dehydrogenase",
        ligands={"*1": "Enz", "*2": "R"},
        result="Fumarate, and one FADH\u2082.",
    )
    rxn.step("Two hydrogens leave: one as H\u207a, one as a hydride to the flavin of FAD.")
    rxn.arrow("O1 lone pair", "H1")
    rxn.arrow("H1-C1 bond", "C1-C3")
    rxn.arrow("C3-H2 bond", "H2-N4")
    rxn.arrow("N4=C16 bond", "C16-C13")
    rxn.arrow("C13=N2 bond", "N2")
    rxn.set_stereo("C1=C3", "E")
    rxn.step("The flavin picks up H\u207a to become FADH\u2082.")
    rxn.arrow("N2 lone pair", "H1")
    rxn.arrow("H1-O1 bond", "O1")
    return rxn


def fumarase() -> Reaction:
    rxn = Reaction(
        "*[O-]",
        "[H]O",
        "[O-]C(=O)/C=C/C(=O)[O-]",
        title="7. Fumarase",
        ligands={"*1": "Enz"},
        result="Malate, only the S form.",
    )
    rxn.step("Water adds to the double bond.")
    rxn.arrow("O1 lone pair", "H1")
    rxn.arrow("H1-O2 bond", "O2-C2")
    rxn.arrow("C2=C3 bond", "C3-C4")
    rxn.arrow("C4=O5 bond", "O5")
    rxn.set_stereo("C2", "S")
    rxn.step("The enzyme gives H\u207a to the other carbon.")
    rxn.arrow("O5 lone pair", "O5-C4")
    rxn.arrow("C4=C3 bond", "C3-H1")
    rxn.arrow("H1-O1 bond", "O1")
    return rxn


def malate_dehydrogenase() -> Reaction:
    rxn = Reaction(
        "*[O-]",
        "[H]O[C@@]([H])(CC(=O)[O-])C(=O)[O-]",
        NAD,
        title="8. Malate dehydrogenase",
        ligands={"*1": "Enz", "*2": "R"},
        result="Oxaloacetate again, ready for the next acetyl-CoA. Third NADH.",
    )
    rxn.step("Oxidation: a hydride moves to NAD\u207a.")
    rxn.arrow("O1 lone pair", "H1")
    rxn.arrow("H1-O2 bond", "O2-C1")
    rxn.arrow("C1-H2 bond", "H2-C8")
    rxn.arrow("C8=C6 bond", "C6-C5")
    rxn.arrow("C5=N1 bond", "N1")
    return rxn


STEPS = [
    citrate_synthase,
    aconitase,
    isocitrate_dehydrogenase,
    ketoglutarate_dehydrogenase,
    succinyl_coa_synthetase,
    succinate_dehydrogenase,
    fumarase,
    malate_dehydrogenase,
]
