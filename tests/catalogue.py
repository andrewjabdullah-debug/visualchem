"""Textbook reactions with the products a textbook gives, written out by hand.

Each entry is: name, reactants, steps, products. A step is a string of arrows "from>to",
separated by spaces. A leading "~" makes an arrow a fishhook, which moves one electron.
"""

from visualchem import Reaction

CATALOGUE = [
    # Substitution
    ("SN2 with cyanide", "[C-]#N CCCBr", ["C1>C4 C4-Br1>Br1"], "CCCC#N [Br-]"),
    (
        "SN2 inversion",
        "[N-]=[N+]=[N-] CC[C@H](C)Br",
        ["N1>C3 C3-Br1>Br1"],
        "CC[C@@H](C)N=[N+]=[N-] [Br-]",
    ),
    (
        "SN2 with a thiolate",
        "C[S-] C[C@@H](OS(C)(=O)=O)CC",
        ["S1>C3 C3-O1>O1"],
        "CS[C@@H](C)CC CS(=O)(=O)[O-]",
    ),
    ("Williamson ether", "CC[O-] CI", ["O1>C3 C3-I1>I1"], "CCOC [I-]"),
    ("Finkelstein", "[I-] CCCl", ["I1>C2 C2-Cl1>Cl1"], "CCI [Cl-]"),
    (
        "SN1 solvolysis",
        "CC(C)(C)Br O([H])[H] O",
        ["C2-Br1>Br1", "O1>C2", "O2>H1 O1-H1>O1"],
        "CC(C)(C)O [OH3+] [Br-]",
    ),
    ("SN2 prime", "C[S-] C=CCCl", ["S1>C2 C2=C3>C3-C4 C4-Cl1>Cl1"], "C=CCSC [Cl-]"),
    ("Epoxide opening, base", "C[O-] C[C@H]1CO1", ["O1>C4 C4-O2>O2"], "C[C@H]([O-])COC"),
    ("Epoxide opening, acid", "CO C[C@@]1(CC)C[OH+]1", ["O1>C3 C3-O2>O2"], "C[OH+][C@@](C)(CC)CO"),
    (
        "Mitsunobu inversion",
        "CC(=O)[O-] CC[C@H](C)O[P+](C)(C)C",
        ["O2>C5 C5-O3>O3-P1"],
        "CC[C@@H](C)OC(C)=O CP(C)(C)=O",
    ),
    (
        "SNAr",
        "C[O-] O=[N+]([O-])c1ccc(F)cc1",
        ["O1>C5 C5=C6>C6-C7 C2=C7>C2-N1 N1=O2>O2", "O2>O2-N1 C2-N1>C2-C7 C6-C7>C5-C6 C5-F1>F1"],
        "COc1ccc([N+](=O)[O-])cc1 [F-]",
    ),
    (
        "Benzyne",
        "[NH2-] C1([H])=C(Br)C=CC=C1",
        ["N1>H1 C1-H1>C1-C2 C2-Br1>Br1"],
        "C1=C=CC=CC=1|C1#CC=CC=C1 N [Br-]",
    ),
    # Elimination
    (
        "E2 anti",
        "[OH-] C[C@@H](Br)[C@]([H])(C)c1ccccc1",
        ["O1>H1 C3-H1>C2-C3 C2-Br1>Br1"],
        "C/C=C(\\C)c1ccccc1 O [Br-]",
    ),
    ("E1", "CC([OH2+])(C)C[H] O", ["C2-O1>O1", "O2>H1 C4-H1>C2-C4"], "C=C(C)C O [OH3+]"),
    (
        "E1cB",
        "O=CC([H])C(O)C [OH-]",
        ["O3>H1 C2-H1>C1-C2 C1=O1>O1", "O1>O1-C1 C1-C2>C2-C3 C3-O2>O2"],
        "CC=CC=O O [OH-]",
    ),
    ("Hofmann", "[OH-] C([H])C(C)[N+](C)(C)C", ["O1>H1 C1-H1>C1-C2 C2-N1>N1"], "C=CC O CN(C)C"),
    ("Cope elimination", "C([H])C[N+](C)(C)[O-]", ["O1>H1 C1-H1>C1-C2 C2-N1>N1"], "C=C CN(C)O"),
    (
        "Alkyne from a vinyl bromide",
        "[NH2-] CC([H])=C(C)Br",
        ["N1>H1 C2-H1>C2-C3 C3-Br1>Br1"],
        "CC#CC N [Br-]",
    ),
    # Addition to alkenes and alkynes
    ("HBr, Markovnikov", "CC(C)=C [H]Br", ["C2=C4>C4-H1 H1-Br1>Br1", "Br1>C2"], "CC(C)(C)Br"),
    ("Hydration", "CC=C [H][OH2+] O O", ["C2=C3>C3-H1 H1-O1>O1", "O2>C2"], "CC(C)[OH2+] O O"),
    ("Hydride shift", "CC([H])(C)[CH+]C [Br-]", ["C2-H1>H1-C4", "Br1>C2"], "CCC(C)(C)Br"),
    ("Methyl shift", "CC(C)(C)[CH+]C [Cl-]", ["C2-C1>C1-C5", "Cl1>C2"], "CC(C)C(C)(C)Cl"),
    (
        "Anti dibromination",
        "C/C=C/C BrBr",
        ["C2=C3>C3-Br1 Br1>C2 Br1-Br2>Br2", "Br2>C2 C2-Br1>Br1"],
        "C[C@H](Br)[C@@H](C)Br",
    ),
    (
        "Bromohydrin",
        "C1=CCCC1 BrBr O",
        ["C1=C2>C2-Br1 Br1>C1 Br1-Br2>Br2", "O1>C1 C1-Br1>Br1"],
        "[OH2+][C@@H]1CCC[C@H]1Br|[OH2+][C@H]1CCC[C@@H]1Br [Br-]",
    ),
    (
        "Epoxidation, trans",
        "C/C=C/C CC(=O)OO[H]",
        ["C2=C3>C3-O3 O2-O3>C6-O2 C6=O1>O1-H1 O3-H1>O3-C2"],
        "C[C@@H]1O[C@H]1C|C[C@H]1O[C@@H]1C CC(=O)O",
    ),
    (
        "Hydroboration, syn",
        "CC1=CCCC1 [H]B",
        ["C2=C3>C3-B1 H1-B1>H1-C2"],
        "B[C@@H]1CCC[C@H]1C|B[C@H]1CCC[C@@H]1C",
    ),
    (
        "Boronate oxidation",
        "CC[C@H](C)[B-](C)(C)OO",
        ["B1-C3>C3-O1 O1-O2>O2"],
        "CC[C@H](C)OB(C)C [OH-]",
    ),
    (
        "Osmylation, syn",
        "C1=CCCC1 O=[Os](=O)(=O)=O",
        ["C1=C2>C2-O1 O1=Os1>Os1 Os1=O2>O2-C1"],
        "O=[Os]1(=O)O[C@H]2CCC[C@H]2O1",
    ),
    (
        "Ozonolysis start",
        "CC=C(C)C [O-][O+]=O",
        ["O1>C2 C2=C3>C3-O3 O3=O2>O2"],
        "C[C@@H]1OOOC1(C)C|C[C@H]1OOOC1(C)C",
    ),
    (
        "Simmons-Smith",
        "C/C=C\\C IC[Zn]I",
        ["C2=C3>C3-C5 C5-Zn1>C5-C2 C5-I1>I1"],
        "C[C@@H]1C[C@@H]1C I[Zn+] [I-]",
    ),
    ("Dichlorocarbene, syn", "C/C=C\\C Cl[C]Cl", ["C2=C3>C3-C5 C5>C2"], "C[C@@H]1[C@H](C)C1(Cl)Cl"),
    ("Alkyne with HBr", "CC#C [H]Br", ["C2#C3>C3-H1 H1-Br1>Br1", "Br1>C2"], "C=C(C)Br"),
    # Carbonyls
    (
        "Hydride reduction",
        "[H][B-]([H])([H])[H] CC(=O)CC",
        ["H1-B1>H1-C2 C2=O1>O1"],
        "CCC(C)[O-] B",
    ),
    ("Grignard addition", "C[Mg]Br CC=O", ["C1-Mg1>C1-C3 C3=O1>O1"], "CC(C)[O-] Br[Mg+]"),
    ("Hemiacetal, base", "C[O-] CC=O", ["O1>C3 C3=O2>O2"], "COC(C)[O-]"),
    ("Acetal, acid", "CO CC=[O+]C", ["O1>C3 C3=O2>O2"], "COC(C)[OH+]C"),
    (
        "Imine",
        "CN([H])C(C)(C)[OH2+] O",
        ["N1>N1-C2 C2-O1>O1", "O2>H1 N1-H1>N1"],
        "CN=C(C)C O [OH3+]",
    ),
    ("Enamine", "C1CCN(C1)[C+](C)C([H]) O", ["O1>H1 C7-H1>C5-C7"], "C=C(C)N1CCCC1 [OH3+]"),
    (
        "Wittig",
        "C=P(C)(C)C CC=O",
        ["C1=P1>C1-C6 C6=O1>O1-P1", "C1-P1>C1-C6 C6-O1>O1-P1"],
        "C=CC CP(C)(C)=O",
    ),
    (
        "Aldol",
        "[H]CC=O [OH-] CC=O",
        ["O2>H1 C1-H1>C1-C2 C2=O1>O1", "O1>O1-C2 C1=C2>C1-C4 C4=O3>O3"],
        "CC([O-])CC=O O",
    ),
    (
        "Claisen condensation",
        "[CH2-]C(=O)OC CC(=O)OC",
        ["C1>C5 C5=O3>O3", "O3>O3-C5 C5-O4>O4"],
        "COC(=O)CC(C)=O C[O-]",
    ),
    (
        "Michael addition",
        "CC(=O)[CH-]C(C)=O C=CC(C)=O",
        ["C3>C6 C6=C7>C7-C8 C8=O3>O3"],
        "CC(=O)C(CC=C(C)[O-])C(C)=O",
    ),
    (
        "Saponification",
        "[OH-] CC(=O)OCC",
        ["O1>C2 C2=O2>O2", "O2>O2-C2 C2-O3>O3"],
        "CC(=O)O CC[O-]",
    ),
    (
        "Amide from an acid chloride",
        "CN CC(=O)Cl",
        ["N1>C3 C3=O1>O1", "O1>O1-C3 C3-Cl1>Cl1"],
        "C[NH2+]C(C)=O [Cl-]",
    ),
    ("Cyanohydrin", "[C-]#N CC(C)=O", ["C1>C3 C3=O1>O1"], "CC(C)([O-])C#N"),
    (
        "Baeyer-Villiger",
        "C[C@H](CC)C(C)(O)OOC(C)=O",
        ["C2-C5>C2-O2 O2-O3>O3 O1>O1-C5"],
        "C[C@H](CC)OC(C)=[OH+] CC(=O)[O-]",
    ),
    ("Beckmann", "CC(C)=N[OH2+] O", ["C1-C2>C1-N1 N1-O1>O1", "O2>C2"], "CN=C(C)[OH2+] O"),
    (
        "Pinacol",
        "CC(O)(C)C(C)(C)[OH2+]",
        ["C4-O2>O2", "C1-C2>C1-C4 O1>O1-C2"],
        "CC(=[OH+])C(C)(C)C O",
    ),
    (
        "Hofmann rearrangement",
        "CC[C@H](C)C(=O)[N-]Br",
        ["C3-C5>C3-N1 N1-Br1>Br1 N1>N1-C5"],
        "CC[C@H](C)N=C=O [Br-]",
    ),
    ("Wolff-Kishner end", "[OH-] CC(C)N=N[H]", ["O1>H1 N2-H1>N1-N2 C2-N1>C2"], "C[CH-]C N#N O"),
    (
        "Decarboxylation",
        "CC(=O)CC(=O)O[H]",
        ["C2=O1>O1-H1 O3-H1>O3-C4 C3-C4>C2-C3"],
        "C=C(C)O O=C=O",
    ),
    ("Cannizzaro", "[OH-] O=CC(C)(C)C", ["O1>C1 C1=O2>O2"], "CC(C)(C)C(O)[O-]"),
    # Aromatic substitution
    (
        "Nitration",
        "C1([H])=CC=CC=C1 O=[N+]=O O",
        ["C1=C2>C1-N1 N1=O1>O1"],
        "O=[N+]([O-])C1C=CC=C[CH+]1 O",
    ),
    (
        "Bromination",
        "C1([H])=CC=CC=C1 BrBr [OH-]",
        ["C1=C2>C1-Br1 Br1-Br2>Br2", "O1>H1 C1-H1>C1-C2"],
        "Brc1ccccc1 [Br-] O",
    ),
    (
        "Friedel-Crafts acylation",
        "C1([H])=CC=CC=C1 CC#[O+] [Cl-]",
        ["C1=C2>C1-C8 C8#O1>O1", "Cl1>H1 C1-H1>C1-C2"],
        "CC(=O)c1ccccc1 Cl",
    ),
    # Pericyclic
    (
        "Diels-Alder with an alkyne",
        "C=CC=C COC(=O)C#CC(=O)OC",
        ["C1=C2>C2-C3 C3=C4>C4-C7 C7#C8>C8-C1"],
        "COC(=O)C1=C(C(=O)OC)CC=CC1",
    ),
    ("Azide-alkyne", "CN=[N+]=[N-] C#CC", ["N3>C2 C2#C3>C3-N1 N1=N2>N2"], "Cc1cnnn1C"),
    ("Nitrone cycloaddition", "C=[N+](C)[O-] C=C", ["O1>C3 C3=C4>C4-C1 C1=N1>N1"], "CN1CCCO1"),
    ("Claisen rearrangement", "C=COCC=C", ["C1=C2>C1-C5 C4=C5>C3-C4 O1-C3>C2-O1"], "C=CCCC=O"),
    ("Cope rearrangement", "C=CCCC=C", ["C1=C2>C2-C3 C3-C4>C4-C5 C5=C6>C6-C1"], "C=CCCC=C"),
    ("Electrocyclization", "C=C/C=C\\C=C", ["C1=C2>C2-C3 C3=C4>C4-C5 C5=C6>C6-C1"], "C1=CCCC=C1"),
    ("Retro Diels-Alder", "C1=CC2CC1CC2", ["C1=C2>C2-C3 C3-C7>C6-C7 C5-C6>C1-C5"], "C1=CCC=C1 C=C"),
    ("Ene reaction", "[H]CC=C C=O", ["H1-C1>C1-C2 C2=C3>C3-C4 C4=O1>O1-H1"], "C=CCCO"),
    ("Photochemical [2+2]", "C=C C=C", ["C1=C2>C2-C3 C3=C4>C4-C1"], "C1CCC1"),
    (
        "Retro Diels-Alder keeps cis",
        "C[C@H]1CC=CC[C@H]1C",
        ["C4=C5>C5-C6 C6-C7>C2-C7 C2-C3>C3-C4"],
        "C/C=C\\C C=CC=C",
    ),
    (
        "Retro Diels-Alder keeps trans",
        "C[C@H]1CC=CC[C@@H]1C",
        ["C4=C5>C5-C6 C6-C7>C2-C7 C2-C3>C3-C4"],
        "C/C=C/C C=CC=C",
    ),
    ("Ring opening of a cyclobutene", "C1=CCC1", ["C1=C2>C2-C3 C3-C4>C1-C4"], "C=CC=C"),
    ("Sulfolene extrusion", "O=S1(=O)CC=CC1", ["C2=C3>C3-C4 C4-S1>S1 C1-S1>C1-C2"], "C=CC=C O=S=O"),
    ("Aza-Diels-Alder", "C=CC=C C=NC", ["C1=C2>C2-C3 C3=C4>C4-C5 C5=N1>N1-C1"], "CN1CC=CCC1"),
    # Stereochemistry over several steps
    (
        "Double inversion",
        "C[S-] CC[C@H](C)Br [I-]",
        ["I1>C4 C4-Br1>Br1", "S1>C4 C4-I1>I1"],
        "CC[C@H](C)SC [Br-] [I-]",
    ),
    (
        "Neighbouring group, retention",
        "[O-]C(=O)[C@H](C)Br [OH-]",
        ["O1>C2 C2-Br1>Br1", "O3>C2 C2-O1>O1"],
        "C[C@H](O)C(=O)[O-] [Br-]",
    ),
    (
        "Epoxide from a trans bromohydrin",
        "[O-][C@@H]1CCCC[C@H]1Br",
        ["O1>C6 C6-Br1>Br1"],
        "C1CC[C@@H]2O[C@@H]2C1 [Br-]",
    ),
    (
        "Trans diol from an epoxide",
        "[OH-] C1CC[C@@H]2O[C@@H]2C1",
        ["O1>C4 C4-O2>O2"],
        "[O-][C@@H]1CCCC[C@H]1O|[O-][C@H]1CCCC[C@@H]1O",
    ),
    (
        "Migration to a stereocenter",
        "C[C@H](Br)[B-](C)(C)CC",
        ["C5-B1>C2-C5 C2-Br1>Br1"],
        "C[C@@H](CC)B(C)C [Br-]",
    ),
    (
        "Wittig, trans ring gives trans",
        "C[C@H]1OP(C)(C)(C)[C@@H]1C",
        ["C6-P1>C2-C6 C2-O1>O1-P1"],
        "C/C=C/C CP(C)(C)=O",
    ),
    ("Grob fragmentation", "[O-]CCC(C)Br", ["O1>O1-C1 C1-C2>C2-C3 C3-Br1>Br1"], "C=O CC=C [Br-]"),
    (
        "Iodolactonization",
        "[O-]C(=O)CCC=C II",
        ["C4=C5>C5-I1 I1>C4 I1-I2>I2", "O1>C4 C4-I1>I1"],
        "O=C1CC[C@H](CI)O1|O=C1CC[C@@H](CI)O1 [I-]",
    ),
    # Radicals
    (
        "Radical chlorination",
        "[Cl] [H]CC ClCl",
        ["~Cl1>H1-Cl1 ~C1-H1>H1-Cl1 ~C1-H1>C1", "~C1>C1-Cl2 ~Cl2-Cl3>C1-Cl2 ~Cl2-Cl3>Cl3"],
        "CCCl Cl [Cl]",
    ),
    (
        "Tin hydride reduction",
        "C[Sn](C)C BrCCC C[Sn](C)(C)[H]",
        ["~Sn1>Sn1-Br1 ~Br1-C4>Sn1-Br1 ~Br1-C4>C4", "~C4>C4-H1 ~H1-Sn2>C4-H1 ~H1-Sn2>Sn2"],
        "CCC C[Sn](C)(C)Br C[Sn](C)C",
    ),
    (
        "Barton decarboxylation step",
        "CCC(=O)[O]",
        ["~O2>O2-C3 ~C2-C3>O2-C3 ~C2-C3>C2"],
        "C[CH2] O=C=O",
    ),
    (
        "Peroxide homolysis",
        "CC(C)(C)OOC(C)(C)C",
        ["~O1-O2>O1 ~O1-O2>O2"],
        "CC(C)(C)[O] CC(C)(C)[O]",
    ),
    (
        "Disproportionation",
        "C[CH2] [H]C[CH2]",
        ["~C2>C2-H1 ~C3-H1>C2-H1 ~C3-H1>C3-C4 ~C4>C3-C4"],
        "CC C=C",
    ),
    # Metals
    (
        "Stille transmetalation",
        "C[Pd]Br C=C[Sn](C)(C)C",
        ["C3-Sn1>C3-Pd1 Pd1-Br1>Br1-Sn1"],
        "C=C[Pd]C C[Sn](C)(C)Br",
    ),
    ("Sonogashira end", "CC#C[Pd]c1ccccc1", ["C3-Pd1>C3-C4 C4-Pd1>Pd1"], "CC#Cc1ccccc1 [Pd]"),
    ("CO insertion", "C[Pd]I [C-]#[O+]", ["C2>Pd1", "C1-Pd1>C1-C2 C2#O1>O1"], "CC(=O)[Pd]I"),
    (
        "Gilman coupling",
        "C[Cu-]C CI",
        ["Cu1>C3 C3-I1>I1", "Cu1-C1>C1-C3 Cu1-C3>Cu1"],
        "CC C[Cu] [I-]",
    ),
]


def build(entry, smiles=None, names=None):
    """The reaction for an entry. ``smiles`` and ``names`` swap in a rewritten input."""
    name, reactants, steps, _ = entry
    rxn = Reaction(*(smiles or reactants.split()), title=name)

    def place(text):
        parts = text.replace("=", "-").replace("#", "-").split("-")
        return "-".join(names[p] for p in parts) if names else text

    for step in steps:
        rxn.step()
        for arrow in step.split():
            source, target = (place(text) for text in arrow.lstrip("~").split(">"))
            (rxn.fishhook if arrow.startswith("~") else rxn.arrow)(source, target)
    return rxn
