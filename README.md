# visualchem

Animate organic reaction mechanisms with a few lines of Python. Built on [Manim](https://www.manim.community).
This is designed for educators to demonstrate organic chemistry reactions easily. 

<p align="center">
  <img src="https://raw.githubusercontent.com/andrewjabdullah-debug/visualchem/main/docs/sn2_inversion.gif" width="49%" alt="SN2: hydroxide attacks 2-bromobutane, bromide leaves, and the stereocenter changes from S to R">
  <img src="https://raw.githubusercontent.com/andrewjabdullah-debug/visualchem/main/docs/diels_alder.gif" width="49%" alt="Diels-Alder: cyclopentadiene and maleic anhydride join into a bridged ring, endo">
  <img src="https://raw.githubusercontent.com/andrewjabdullah-debug/visualchem/main/docs/suzuki.gif" width="99%" alt="Suzuki coupling: palladium joins two benzene rings in three steps">
  <a href="https://github.com/andrewjabdullah-debug/visualchem/blob/main/docs/krebs_cycle.mp4"><img src="https://raw.githubusercontent.com/andrewjabdullah-debug/visualchem/main/docs/krebs_cycle.gif" width="99%" alt="The last step of the Krebs cycle: malate is oxidized to oxaloacetate, shown between two views of the whole cycle"></a>
</p>

The last clip is one step of the Krebs cycle. [Watch all eight](https://github.com/andrewjabdullah-debug/visualchem/blob/main/docs/krebs_cycle.mp4) (3 minutes).

```
pip install visualchem
```

```python
from visualchem import Reaction

rxn = Reaction("[OH-]", "CBr", title="SN2 substitution", show_h="C1")
rxn.arrow(from_="O1 lone pair", to="C1")
rxn.arrow(from_="C1-Br1 bond", to="Br1")

print(rxn.products)       # ['CO', '[Br-]']
rxn.animate("sn2.mp4")
```

You write the reactants and the curved arrows. The library works out the products, charges and
lone pairs, lays out the molecules, and animates the electrons.

## Install

You need Python 3.11 or newer. LaTeX is not needed.

- **Windows:** run the `pip install` command above.
- **Mac:** run `brew install pkg-config cairo pango` first, then the command above.
- **Ubuntu or Debian:** run
  `sudo apt install build-essential python3-dev libcairo2-dev libpango1.0-dev` first, then the
  command above.

To try it, save the Python code above as `my_reaction.py` and run `python my_reaction.py`. It saves
`sn2.mp4` in the same folder. The [examples folder](https://github.com/andrewjabdullah-debug/visualchem/tree/main/examples)
has the code for the animations at the top and 16 more reactions.

If the install fails, see [Manim's install guide](https://docs.manim.community/en/stable/installation.html).

## Make your own

1. **Write the reactants as SMILES**, a short text form for molecules. Most drawing tools and
   PubChem can give you the SMILES for a molecule.
2. **Check the names** with `print(rxn.atoms)` and `print(rxn.bonds)`. Atoms are numbered per
   element, in SMILES order: `C1`, `C2`, `O1`. Benzene rings are stored with fixed double bonds,
   so look up which ones are double before you use them.
3. **Add arrows.** Each one moves two electrons.

   | From | To | Meaning |
   | --- | --- | --- |
   | `"O1 lone pair"` | `"C1"` | a lone pair forms a new bond |
   | `"C1-Br1 bond"` | `"Br1"` | a bond breaks and its electrons go to one atom |
   | `"C2=O2 bond"` | `"O2"` | a double bond opens; `=` checks that it really is double |
   | `"O2 lone pair"` | `"C2-O2"` | a lone pair makes an existing bond a double bond |
   | `"H1-C1 bond"` | `"C1-C2"` | a bond's electrons shift into the next bond |

4. **Start a new step** with `rxn.step("Caption")`. Arrows in the same step happen together.

To move a hydrogen, write it out in the SMILES, such as `[H]CC(C)Br`, so that it has a name.
`show_h="C1"` draws every hydrogen on that carbon.

| To do this | Use |
| --- | --- |
| Save a video or GIF | `rxn.animate("out.mp4", quality="high")` (`low`, `medium`, `high`, `4k`) |
| Save a still with arrows | `rxn.image("out.png", step=1)` |
| Use a white background | `theme="light"` |
| Use organic line drawings | `carbons="lines"` (`"ends"` writes out CH₃ groups, `"all"` writes every carbon) |
| Label R, S, E and Z | `show_stereo=True` |
| Label metal oxidation states | `show_oxidation=True` |
| Show every lone pair, or none | `lone_pairs="all"` or `"none"` |
| Change the pace | `speed=1.5` |
| Flip an arrow's curve | `rxn.arrow(..., bend="left")` or `"right"` |
| Play it inside your own Manim scene | `rxn.play(self)` |
| Save the reaction as plain data | `rxn.to_dict()`, and `Reaction.from_dict(data)` to load it |

## Stereochemistry

Write it in the SMILES with `@`, `@@`, `/` and `\`, as PubChem does ("Isomeric SMILES"). Wedges and
dashes are drawn for you, and the arrangement is followed through every step:

- **SN2** inverts the carbon that is attacked.
- **A group that migrates** with its electrons keeps its arrangement.
- **E2** assumes H and the leaving group are on opposite sides (anti). If both carbons are
  stereocenters, that decides E or Z.
- **Two bonds formed at once**, as in Diels-Alder or epoxidation, land on the same face. Cis stays
  cis and trans stays trans.
- **A carbon that goes flat**, as in SN1, loses its R or S. A new stereocenter is drawn without
  wedges, because either arrangement can form.

To show one particular product, choose it in the step that makes it:

```python
rxn.set_stereo("C3", "R")       # or "C2=C3" with "E" or "Z"
```

`print(rxn.stereo)` lists the labels before the first step and after each one. A small `r` or `s`
is not a mistake: it marks a center that differs only in how two mirror-image arms are arranged, as
in 1,4-disubstituted cyclohexanes. When neither the SMILES nor the arrows say whether a double bond
is E or Z, it is drawn as E, with no label.

`examples/sn2_inversion.py` and `examples/e2_stereo.py` show SN2 and E2.

## Ring-forming reactions

Write the arrows as usual. When two molecules join at two places in one step, they are turned to
face each other. When the two ends of one molecule join, the chain is curled up first.

```python
rxn = Reaction("C1=CC=CC1", "C=CC(=O)OC", title="Diels-Alder")
rxn.arrow("C1=C2", "C2-C3")
rxn.arrow("C3=C4", "C4-C6")
rxn.arrow("C6=C7", "C7-C1")
rxn.exo("C8")        # leave this out for endo
```

- **Endo or exo:** endo is drawn unless you call `rxn.exo()`. This is a drawing choice, not a
  prediction. The endo group is the one with a C=O, C≡N or similar next to the double bond. If you
  mean another group, name its first atom: `rxn.endo("C8")`. With only alkyl groups there is no
  strong endo preference, so choose for yourself.
- **Mirror images:** if both form equally, one is drawn, the video says so, and `rxn.racemic` is
  `True`. To draw the other one, use `set_stereo` with the opposite label.
- **Unknown geometry:** if a reacting C=C could be cis or trans and the SMILES does not say, the new
  centers are left without wedges.

`examples/diels_alder.py`, `epoxidation.py`, `bromination.py`, `claisen.py` and `ring_closing.py`
show these.

## Radical reactions

Write a radical in square brackets, with its hydrogens: `[Br]`, `[CH3]`, `C[CH]C`. Its unpaired
electron is drawn as a single dot. Use `rxn.fishhook` to move one electron:

```python
rxn = Reaction("[Br]", "C=CC", title="Radical addition")
rxn.fishhook("Br1 radical", "C1-Br1")     # these two meet and make the new bond
rxn.fishhook("C1=C2 bond", "C1-Br1")
rxn.fishhook("C1=C2 bond", "C2")          # the other electron stays on C2
```

A new bond takes two fishhooks, and so does a bond that breaks evenly. If one is missing, the error
says which bond. Two unpaired electrons on one atom, as in the carbene `Cl[C]Cl`, are read as a lone
pair. A new stereocenter from a radical is left open, because a radical can react on either face.

`examples/radical_bromination.py`, `radical_addition.py`, `radical_cyclization.py` and
`radical_polymerization.py` show these.

## Metal-catalyzed reactions

Write the metal in square brackets and the ligands that only watch as a short label:

```python
rxn = Reaction("[Pd]", "Brc1ccccc1", ligands={"Pd1": "L2"})
rxn.arrow("Pd1 lone pair", "Pd1-C1")      # oxidative addition
rxn.arrow("C1-Br1 bond", "Pd1-Br1")
print(rxn.oxidation_states)               # [{'Pd1': 0}, {'Pd1': 2}]
```

| Step | Arrows |
| --- | --- |
| Oxidative addition | `"Pd1 lone pair"` to `"Pd1-C1"`, and `"C1-Br1"` to `"Pd1-Br1"` |
| Transmetalation | `"C2-B1"` to `"C2-Pd1"`, and `"Pd1-Br1"` to `"Br1"` |
| Migratory insertion | `"C3=C4"` to `"C4-Pd1"`, and `"C1-Pd1"` to `"C1-C3"` |
| Beta-hydride elimination | `"C3-H1"` to `"H1-Pd1"`, and `"C4-Pd1"` to `"C3-C4"` |
| Reductive elimination | `"Pd1-C1"` to `"C1-C2"`, and `"Pd1-C2"` to `"Pd1"` |

- **Electrons:** a transition metal can hold up to 18 electrons. Only the pairs that move are drawn.
  Ligands written as a label are not counted.
- **Oxidation states:** metal-carbon double bonds (carbenes) count as neutral, so a Grubbs catalyst
  is Ru(II).
- **Ligands drawn in full:** write `CP(C)(C)->[Pd]`, where the arrow means the ligand lends both
  electrons. Large ligands crowd the picture, so a label usually looks better.
- **Stereochemistry:** insertion adds to one face, beta-hydride elimination takes H from the same
  side as the metal, and transmetalation and reductive elimination keep the arrangement at carbon.
  Oxidative addition inverts if the leaving group's arrow goes to the leaving group (`"C1-Br1"` to
  `"Br1"`), and keeps the arrangement if it goes to the metal.
- **Which hydrogen:** if a CH2 has two hydrogens written out, the one you remove can decide E or Z.

`examples/suzuki.py`, `heck.py`, `buchwald_hartwig.py` and `metathesis.py` show these.

## Large molecules

Write `*` for the part of a big molecule that only watches, and give it a short name:

```python
rxn = Reaction("*[O-]", "[H]CC(=O)S*", ligands={"*1": "Enz", "*2": "CoA"})
```

Without a name it is drawn as R. A reaction reads best with up to about five molecules on screen, so
split a long pathway into one `Reaction` per enzyme. `examples/krebs_steps.py` has all eight steps
of the Krebs cycle written this way, and `krebs_cycle.py` plays them in one Manim scene with a map of
the cycle in between.

## What is chemistry and what is illustration

- **Checked:** charge and electrons are conserved, and a step that gives an atom too many
  electrons is refused with a reason.
- **Illustrated:** the motion. Atoms glide between textbook drawings. No energies, speeds or real
  3D paths are calculated.
- **Up to you:** whether the reaction really happens. The library follows your arrows and does not
  predict mechanisms.

## How far to trust it

You draw the arrows and visualchem works out what they lead to: the products, charges, electrons and
stereochemistry. It checks that every step obeys the rules of bonding. It does not know whether the
reaction would really happen, how fast, or which of two possible products wins.

- `tests/catalogue.py` holds 86 textbook reactions with their known products. The tests compare
  products, R/S and E/Z labels, and drawings for all of them.
- A step that cannot happen is refused with the reason. Examples are a fifth bond to carbon, or an
  E2 in a small ring when the hydrogen and the leaving group are on the same face.
- Where the arrows do not decide the stereochemistry, the center is left without a wedge. Set it
  with `set_stereo`.
- Double bonds stay where you write them. Benzene written in lowercase, `c1ccccc1`, has its double
  bonds placed for you, so write `C1=CC=CC=C1` when an arrow must start from a particular one.

## Not supported yet

- Stereochemistry of electrocyclic reactions (conrotatory or disrotatory), Cope and Claisen
  rearrangements, and retro Diels-Alder. Use `set_stereo`.
- Intramolecular Diels-Alder: the product is right, but the starting chain is not folded neatly and
  its new stereocenters are left open.
- Chair cyclohexanes, Newman projections and Fischer projections.
- Single-electron transfer from a metal or a lone pair, as in the Birch reduction.
- Alkenes or rings bound side-on to a metal (pi complexes), and the shapes of metal complexes.
- Catalytic cycles drawn as a circle. The steps play one after another. `examples/krebs_cycle.py`
  shows how to draw a circle yourself with Manim.
- Energy diagrams, reagents over an arrow, and 3D.

## Development

Download the code, run `pip install -e ".[dev]"` in its folder, then `pytest`. The chemistry is in `model.py`, atom positions in
`layout.py`, and everything that uses Manim in `drawing.py`.

## License

[MIT](https://github.com/andrewjabdullah-debug/visualchem/blob/main/LICENSE). Anyone may use, change and share this, as long as they keep the copyright notice.
