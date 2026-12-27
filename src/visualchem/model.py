"""The chemistry: atoms, bonds, lone pairs, and what a curved arrow does to them.

Nothing in this module knows about drawing.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection
from dataclasses import dataclass, field, replace
from functools import reduce

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdCIPLabeler, rdDepictor


class ChemistryError(ValueError):
    """An input or a curved arrow that does not make chemical sense."""


@dataclass(frozen=True)
class Atom:
    symbol: str
    name: str  # unique within the reaction, such as "C1"
    hydrogens: int  # hydrogens written in the label rather than drawn as atoms
    isotope: int = 0  # mass number, if the SMILES gives one

    @property
    def label(self) -> str:
        """How to write the atom, such as "D" for deuterium or a raised 13 before C."""
        if self.symbol == "H" and self.isotope in (2, 3):
            return "DT"[self.isotope - 2]
        raised = str(self.isotope or "").translate(str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹"))
        return raised + self.symbol


def bond_key(a: int, b: int) -> tuple[int, int]:
    return (a, b) if a < b else (b, a)


# Atomic numbers of the transition metals
_D_BLOCK = {*range(21, 31), *range(39, 49), *range(72, 81)}


def is_metal(symbol: str) -> bool:
    """Whether an element is a transition metal."""
    return Chem.GetPeriodicTable().GetAtomicNumber(symbol) in _D_BLOCK


UNDRAWN = -1  # stands for a hydrogen or lone pair that is not an atom of its own


def same_handed(a: tuple[int, ...], b: tuple[int, ...]) -> bool:
    """Whether two orderings of the same neighbours describe the same handedness."""
    order = [a.index(n) for n in b]
    swaps = sum(order[i] > order[j] for i in range(4) for j in range(i + 1, 4))
    return swaps % 2 == 0


def mirror(handed: tuple[int, ...]) -> tuple[int, ...]:
    return (*handed[:2], handed[3], handed[2])


@dataclass(frozen=True)
class State:
    """Every atom in the reaction at one moment."""

    atoms: tuple[Atom, ...]
    charges: tuple[int, ...]
    bonds: dict[tuple[int, int], int]  # (atom, atom) -> order
    lone_pairs: dict[int, int]  # pair id -> atom that owns it
    # Unpaired electrons, id -> atom. Their ids are never the same as those of lone pairs.
    singles: dict[int, int] = field(default_factory=dict)
    # Stereocentre -> its four neighbours. Seen from the first, the rest run anticlockwise.
    handed: dict[int, tuple[int, ...]] = field(default_factory=dict)
    # Double bond -> (neighbour of its first atom, neighbour of its second, same side?)
    sides: dict[tuple[int, int], tuple[int, int, bool]] = field(default_factory=dict)
    # Set when one of two equally possible arrangements was picked to draw. Says what the
    # other one is: "mirror image" or "other isomer".
    also: str | None = None

    def neighbours(self, atom: int) -> list[int]:
        return [b if a == atom else a for a, b in self.bonds if atom in (a, b)]

    def pairs_on(self, atom: int) -> list[int]:
        return [pair for pair, owner in self.lone_pairs.items() if owner == atom]

    def singles_on(self, atom: int) -> list[int]:
        return [single for single, owner in self.singles.items() if owner == atom]

    def electrons_around(self, atom: int) -> int:
        shared = sum(order for key, order in self.bonds.items() if atom in key)
        paired = 2 * (shared + self.atoms[atom].hydrogens + len(self.pairs_on(atom)))
        return paired + len(self.singles_on(atom))

    def dative(self) -> dict[tuple[int, int], int]:
        """Bonds in which a neutral ligand, such as a phosphine, lends a metal both electrons.

        Maps (ligand atom, metal) to the atom that carries the + this leaves behind, which is
        the ligand atom itself except in CO. Counted as an ordinary bond, such a bond puts a +
        on the ligand and a - on the metal. Chemists write neither.
        """
        found = {}
        for key, order in self.bonds.items():
            for ligand, metal in (key, key[::-1]):
                if order != 1 or not is_metal(self.atoms[metal].symbol):
                    continue
                if is_metal(self.atoms[ligand].symbol) or any(d == ligand for d, _ in found):
                    continue
                far = [n for n in self.neighbours(ligand) if self.bonds[bond_key(n, ligand)] == 3]
                if self.charges[ligand] > 0:
                    found[ligand, metal] = ligand
                elif self.atoms[ligand].symbol == "C" and far and self.charges[far[0]] > 0:
                    found[ligand, metal] = far[0]
        return found

    @property
    def shown_charges(self) -> tuple[int, ...]:
        """Charges as chemists write them, with neutral ligands left neutral."""
        charges = list(self.charges)
        for (_, metal), positive in self.dative().items():
            charges[positive] -= 1
            charges[metal] += 1
        return tuple(charges)

    def oxidation(self) -> dict[int, int]:
        """The oxidation state of each transition metal.

        Every bonded group takes its electrons with it, except neutral ligands, other metals,
        and a carbene (M=C), which is counted as neutral, as is usual for Grubbs catalysts.
        """
        found = {}
        lent = self.dative()
        for metal, atom in enumerate(self.atoms):
            if not is_metal(atom.symbol):
                continue
            found[metal] = self.shown_charges[metal] + atom.hydrogens
            for n, order in _orders(self, metal).items():
                carbene = self.atoms[n].symbol == "C" and order == 2
                if (n, metal) not in lent and not is_metal(self.atoms[n].symbol) and not carbene:
                    found[metal] += order
        return found

    def fragments(self) -> list[list[int]]:
        seen: set[int] = set()
        found = []
        for start in range(len(self.atoms)):
            if start in seen:
                continue
            group, stack = [], [start]
            seen.add(start)
            while stack:
                atom = stack.pop()
                group.append(atom)
                for other in self.neighbours(atom):
                    if other not in seen:
                        seen.add(other)
                        stack.append(other)
            found.append(sorted(group))
        return found

    def to_mol(self, subset: list[int] | None = None) -> Chem.Mol:
        """An RDKit molecule of these atoms, in the order given."""
        subset = list(range(len(self.atoms))) if subset is None else subset
        index = {atom: i for i, atom in enumerate(subset)}
        mol = Chem.RWMol()
        for atom in subset:
            rd = Chem.Atom(self.atoms[atom].symbol)
            rd.SetFormalCharge(self.charges[atom])
            rd.SetIsotope(self.atoms[atom].isotope)
            rd.SetNumExplicitHs(self.atoms[atom].hydrogens)
            rd.SetNumRadicalElectrons(len(self.singles_on(atom)))
            rd.SetNoImplicit(True)
            mol.AddAtom(rd)
        kinds = {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE, 3: Chem.BondType.TRIPLE}
        lent = {bond_key(*ends): ends for ends in self.dative()}
        for (a, b), order in self.bonds.items():
            if a in index and b in index and (a, b) in lent:
                ligand, metal = lent[a, b]
                mol.AddBond(index[ligand], index[metal], Chem.BondType.DATIVE)
                for atom, shift in ((ligand, -1), (metal, 1)):
                    rd = mol.GetAtomWithIdx(index[atom])
                    rd.SetFormalCharge(rd.GetFormalCharge() + shift)
            elif a in index and b in index:
                mol.AddBond(index[a], index[b], kinds[order])
        for centre, wanted in self.handed.items():
            if centre in index:
                rd = mol.GetAtomWithIdx(index[centre])
                around = [subset[b.GetOtherAtomIdx(index[centre])] for b in rd.GetBonds()]
                # RDKit puts whatever is missing last.
                around += [n for n in wanted if n not in around]
                rd.SetChiralTag(
                    Chem.ChiralType.CHI_TETRAHEDRAL_CCW
                    if same_handed(wanted, tuple(around))
                    else Chem.ChiralType.CHI_TETRAHEDRAL_CW
                )
        for (a, b), (near_a, near_b, together) in self.sides.items():
            if a in index and b in index:
                bond = mol.GetBondBetweenAtoms(index[a], index[b])
                ends = (index[near_a], index[near_b])
                bond.SetStereoAtoms(*(ends if bond.GetBeginAtomIdx() == index[a] else ends[::-1]))
                bond.SetStereo(
                    Chem.BondStereo.STEREOCIS if together else Chem.BondStereo.STEREOTRANS
                )
        return mol.GetMol()

    def stereo(self) -> dict[tuple[int, ...], str]:
        """R or S for each stereocentre, and E or Z for each double bond that has one."""
        mol = self.to_mol()
        Chem.SanitizeMol(mol)
        rdCIPLabeler.AssignCIPLabels(mol)
        found = {}
        for atom in mol.GetAtoms():
            if atom.GetIdx() in self.handed and atom.HasProp("_CIPCode"):
                found[(atom.GetIdx(),)] = atom.GetProp("_CIPCode")
        for bond in mol.GetBonds():
            key = bond_key(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())
            if key in self.sides and bond.HasProp("_CIPCode"):
                found[key] = bond.GetProp("_CIPCode")
        return found

    def smiles(self) -> str:
        """Canonical SMILES, with hydrogens folded back in."""
        mol = self.to_mol()
        Chem.SanitizeMol(mol)
        if self.sides:
            # RDKit writes E and Z from bond directions, which it reads off a drawing.
            rdDepictor.Compute2DCoords(mol)
            Chem.SetDoubleBondNeighborDirections(mol, mol.GetConformer())
            Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
        mol = Chem.RemoveHs(mol)
        return Chem.CanonSmiles(Chem.MolToSmiles(mol))


@dataclass(frozen=True)
class Arrow:
    """One curved arrow: electrons moving from a lone pair, a radical or a bond.

    ``source`` is one atom (its lone pair or unpaired electron) or two atoms (their bond).
    ``target`` is one atom or two atoms (a bond to form or strengthen).
    ``single`` marks a fishhook, which moves one electron rather than two.
    """

    source: tuple[int, ...]
    target: tuple[int, ...]
    bend: str | None = None  # "left" or "right" of travel; None picks a side
    order: int | None = None  # the bond order the author wrote, as in "C1=O1"
    pair: int | None = None  # the lone pair or unpaired electron; filled in when applied
    single: bool = False

    def new_bond(self) -> tuple[int, int] | None:
        """The (donor, acceptor) atoms that end up sharing these electrons."""
        if len(self.source) == 1:
            donor = self.source[0]
            if len(self.target) == 1:
                return donor, self.target[0]
            if donor in self.target:
                return donor, next(a for a in self.target if a != donor)
            return None
        if len(self.target) == 2:
            shared = set(self.source) & set(self.target)
            if len(shared) == 1:
                donor = shared.pop()
                return donor, next(a for a in self.target if a != donor)
        return None


@dataclass
class Step:
    arrows: list[Arrow] = field(default_factory=list)
    caption: str | None = None
    stereo: dict[tuple[int, ...], str] = field(default_factory=dict)  # chosen by the author
    # ("endo" or "exo", the group it describes), when the author chose one.
    approach: tuple[str, int | None] | None = None

    def new_bonds(self, state: State) -> list[tuple[int, int]]:
        """(donor, acceptor) pairs that this step joins for the first time.

        Two fishhooks that meet in one bond count once.
        """
        made: dict[tuple[int, int], tuple[int, int]] = {}
        for arrow in self.arrows:
            pair = arrow.new_bond()
            if pair and bond_key(*pair) not in state.bonds:
                made.setdefault(bond_key(*pair), pair)
        return list(made.values())

    def changing(self) -> set[tuple[int, int]]:
        """Bonds that gain or lose electrons."""
        found = {bond_key(*arrow.source) for arrow in self.arrows if len(arrow.source) == 2}
        return found | {bond_key(*made) for arrow in self.arrows if (made := arrow.new_bond())}


@dataclass(frozen=True)
class Closure:
    """Two molecules joining at two places at once, which closes a ring.

    ``one`` and ``two`` are the chains of atoms inside each molecule, listed so that their
    first atoms bond to each other, and so do their last. A chain can be a single atom.
    """

    one: list[int]
    two: list[int]


def chain(state: State, step: Step, start: int, end: int) -> list[int]:
    """The atoms from ``start`` to ``end``, along the reacting bonds if they connect the two."""

    def shortest(allowed: set[tuple[int, int]]) -> list[int] | None:
        came_from, queue = {start: start}, [start]
        for atom in queue:
            for n in state.neighbours(atom):
                if n not in came_from and bond_key(atom, n) in allowed:
                    came_from[n] = atom
                    queue.append(n)
        if end not in came_from:
            return None
        path = [end]
        while path[-1] != start:
            path.append(came_from[path[-1]])
        return path[::-1]

    return shortest(step.changing() & state.bonds.keys()) or shortest(set(state.bonds)) or []


def closures(state: State, step: Step) -> list[Closure]:
    """Every pair of molecules that this step joins at two places at once."""
    home = {atom: f for f, atoms in enumerate(state.fragments()) for atom in atoms}
    joins: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for a, b in step.new_bonds(state):
        if home[a] != home[b]:
            a, b = (a, b) if home[a] < home[b] else (b, a)
            joins.setdefault((home[a], home[b]), []).append((a, b))
    return [
        Closure(chain(state, step, a, c), chain(state, step, b, d))
        for pairs in joins.values()
        if len(pairs) == 2
        for (a, b), (c, d) in [pairs]
    ]


# Electrons an atom may have around it. Anything not listed can go up to 12.
_LIMITS = {"H": 2, "He": 2, "Li": 8, "Be": 8, "B": 8, "C": 8, "N": 8, "O": 8, "F": 8, "Ne": 8}


def parse(smiles: list[str], show_h: list[str] | str | None = None) -> State:
    """Read reactant SMILES into a starting state."""

    def read(text: str) -> Chem.Mol:
        params = Chem.SmilesParserParams()
        params.removeHs = False
        mol = Chem.MolFromSmiles(text, params)
        if mol is None or not mol.GetNumAtoms():
            raise ChemistryError(f"Could not read the SMILES {text!r}.")
        params.sanitize = False
        written = Chem.MolFromSmiles(text, params)
        if any(atom.GetIsAromatic() for atom in written.GetAtoms()):
            Chem.Kekulize(mol, clearAromaticFlags=True)
            return mol
        # Keep double bonds where the author put them. RDKit would otherwise treat a ring
        # written as C1=CC=CC=C1 as aromatic, and might put them back the other way round.
        steps = Chem.SanitizeFlags
        Chem.SanitizeMol(written, steps.SANITIZE_ALL ^ steps.SANITIZE_SETAROMATICITY)
        Chem.AssignStereochemistry(written, cleanIt=True, force=True)
        return written

    if not smiles:
        raise ChemistryError("Give at least one reactant as SMILES.")
    combined = reduce(Chem.CombineMols, [read(text) for text in smiles])
    combined.UpdatePropertyCache(strict=False)
    if show_h:
        wanted = [show_h] if isinstance(show_h, str) else list(show_h)
        names = _names(combined)
        chosen = [_find(names, name) for name in wanted]
        combined = Chem.AddHs(combined, onlyOnAtoms=chosen)

    table = Chem.GetPeriodicTable()
    names = _names(combined)
    atoms, charges, lone_pairs, singles = [], [], {}, {}
    for rd in combined.GetAtoms():
        i, symbol = rd.GetIdx(), rd.GetSymbol()
        hydrogens = rd.GetTotalNumHs()
        shared = hydrogens + sum(int(b.GetBondTypeAsDouble()) for b in rd.GetBonds())
        # A dative bond ("->") is stored as an ordinary bond with + and -. See State.dative.
        charge = rd.GetFormalCharge()
        for bond in rd.GetBonds():
            if bond.GetBondType() == Chem.BondType.DATIVE:
                charge += 1 if bond.GetBeginAtomIdx() == i else -1
        unshared = table.GetNOuterElecs(rd.GetAtomicNum()) - charge - shared
        atoms.append(Atom(symbol, names[i], hydrogens, rd.GetIsotope()))
        charges.append(charge)
        for _ in range(max(unshared, 0) // 2):
            lone_pairs[len(lone_pairs) + len(singles)] = i
        # SMILES cannot say whether two electrons on one atom, as in a carbene, are paired.
        # They are taken to be, which leaves at most one on its own.
        if unshared > 0 and unshared % 2:
            singles[len(lone_pairs) + len(singles)] = i
    bonds = {
        bond_key(b.GetBeginAtomIdx(), b.GetEndAtomIdx()): int(b.GetBondTypeAsDouble())
        for b in combined.GetBonds()
    }
    handed, sides = {}, {}
    turns = {
        Chem.ChiralType.CHI_TETRAHEDRAL_CCW: lambda n: n,
        Chem.ChiralType.CHI_TETRAHEDRAL_CW: mirror,
    }
    for rd in combined.GetAtoms():
        if rd.GetChiralTag() in turns:
            around = [b.GetOtherAtomIdx(rd.GetIdx()) for b in rd.GetBonds()]
            around += [UNDRAWN] * (4 - len(around))
            handed[rd.GetIdx()] = turns[rd.GetChiralTag()](tuple(around))
    cis = (Chem.BondStereo.STEREOZ, Chem.BondStereo.STEREOCIS)
    trans = (Chem.BondStereo.STEREOE, Chem.BondStereo.STEREOTRANS)
    for b in combined.GetBonds():
        if b.GetStereo() in (*cis, *trans):
            key = bond_key(b.GetBeginAtomIdx(), b.GetEndAtomIdx())
            ends = tuple(b.GetStereoAtoms())
            if key[0] != b.GetBeginAtomIdx():
                ends = ends[::-1]
            sides[key] = (*ends, b.GetStereo() in cis)
    return State(tuple(atoms), tuple(charges), bonds, lone_pairs, singles, handed, sides)


def _names(mol: Chem.Mol) -> list[str]:
    counts: Counter[str] = Counter()
    names = []
    for atom in mol.GetAtoms():
        counts[atom.GetSymbol()] += 1
        names.append(f"{atom.GetSymbol()}{counts[atom.GetSymbol()]}")
    return names


def _find(names: list[str], text: str) -> int:
    text = text.strip()
    if text in names:
        return names.index(text)
    # A bare symbol is enough when only one atom has it.
    matches = [i for i, name in enumerate(names) if name.rstrip("0123456789") == text]
    if len(matches) == 1:
        return matches[0]
    if matches:
        options = ", ".join(names[i] for i in matches)
        raise ChemistryError(f"{text!r} could be any of {options}. Use the numbered name.")
    raise ChemistryError(f"There is no atom {text!r}. The atoms are {', '.join(names)}.")


def read_place(state: State, text: str) -> tuple[int, ...]:
    """Turn "O1", "O1 lone pair", "Br1 radical" or "C1-Br1 bond" into atom indexes."""
    core = text.strip()
    for suffix in ("lone pair", "bond", "radical", "electron"):
        if core.lower().endswith(suffix):
            core = core[: -len(suffix)].strip()
    names = [atom.name for atom in state.atoms]
    parts = [part for part in core.replace("=", "-").replace("#", "-").split("-")]
    if len(parts) not in (1, 2) or not all(p.strip() for p in parts):
        raise ChemistryError(f"Could not read {text!r}. Write an atom ('O1') or a bond ('C1-Br1').")
    found = tuple(_find(names, part) for part in parts)
    if len(set(found)) != len(found):
        raise ChemistryError(f"{text!r} names the same atom twice.")
    return found


def written_order(text: str) -> int | None:
    """The order in "C1=O1" or "C1#N1". A plain "-" could mean any bond."""
    return 2 if "=" in text else 3 if "#" in text else None


def apply_step(state: State, step: Step) -> tuple[State, Step]:
    """Move the electrons. Returns the new state and the step with electrons assigned."""
    names = [atom.name for atom in state.atoms]
    # Electrons are counted one at a time, because a fishhook moves half a bond. An atom owns
    # one of the two electrons in each bond, so its charge shifts by half of each move.
    half_charges = [2 * charge for charge in state.charges]
    shared = {key: 2 * order for key, order in state.bonds.items()}
    lone_pairs, singles = dict(state.lone_pairs), dict(state.singles)
    unused_pairs, unused_singles = dict(lone_pairs), dict(singles)
    next_id = max([*lone_pairs, *singles], default=-1) + 1
    done = []

    def label(place: tuple[int, ...]) -> str:
        return "-".join(names[a] for a in place)

    for arrow in step.arrows:
        count = 1 if arrow.single else 2
        made = arrow.new_bond()
        if arrow.order and state.bonds.get(bond_key(*arrow.source)) != arrow.order:
            kind = {2: "double", 3: "triple"}[arrow.order]
            raise ChemistryError(
                f"{label(arrow.source)} is not a {kind} bond at this point. "
                "print(rxn.bonds) lists the starting bonds."
            )
        if len(arrow.source) == 1:
            atom = arrow.source[0]
            unused = unused_singles if arrow.single else unused_pairs
            moved = next((e for e, owner in unused.items() if owner == atom), None)
            if moved is None:
                raise ChemistryError(_nothing_to_move(state, atom, arrow.single))
            if made is None or made[0] == made[1]:
                thing = "unpaired electron" if arrow.single else "lone pair"
                raise ChemistryError(
                    f"An arrow from the {names[atom]} {thing} must point to another atom, "
                    f"or to a bond that includes {names[atom]}."
                )
            del unused[moved], (singles if arrow.single else lone_pairs)[moved]
            half_charges[atom] += 2 * count
        else:
            key = bond_key(*arrow.source)
            if shared.get(key, 0) < count or key not in state.bonds:
                raise ChemistryError(
                    f"There is no {label(arrow.source)} bond for an arrow to start from."
                )
            shared[key] -= count
            for end in key:
                half_charges[end] += count
            moved = None
            if len(arrow.target) == 1:
                end = arrow.target[0]
                if end not in arrow.source:
                    a, b = (names[i] for i in arrow.source)
                    raise ChemistryError(
                        f"The {label(arrow.source)} electrons could reach {names[end]} from "
                        f"either end. Point the arrow at the new bond instead: "
                        f"'{a}-{names[end]}' or '{b}-{names[end]}'."
                    )
                moved, next_id = next_id, next_id + 1
                (singles if arrow.single else lone_pairs)[moved] = end
                half_charges[end] -= 2 * count
            elif made is None:
                raise ChemistryError(
                    f"The bonds {label(arrow.source)} and {label(arrow.target)} must share "
                    "exactly one atom."
                )
        if made:
            key = bond_key(*made)
            shared[key] = shared.get(key, 0) + count
            for end in key:
                half_charges[end] -= count
        done.append(replace(arrow, pair=moved))

    for key, electrons in shared.items():
        if electrons % 2:
            raise ChemistryError(
                f"This step leaves one electron on its own in the {label(key)} bond. "
                "Fishhooks come in twos there: two to form a bond, and two to break one."
            )
    bonds = {key: electrons // 2 for key, electrons in shared.items() if electrons}
    charges = tuple(half // 2 for half in half_charges)
    after = State(state.atoms, charges, bonds, lone_pairs, singles)
    _check(after)
    after = replace(
        after, handed=_carry_handedness(state, after, done), sides=_carry_sides(state, after)
    )
    _check_small_rings(after)
    options = _added_together(state, after, step)
    after = _choose_stereo(options, step.stereo, settled=after.handed.keys())
    if state.also and not after.also and after.handed:
        after = replace(after, also=state.also)
    return after, replace(step, arrows=done)


def _nothing_to_move(state: State, atom: int, single: bool) -> str:
    name = state.atoms[atom].name
    if single:
        hint = " Use rxn.arrow to move a lone pair." if state.pairs_on(atom) else ""
        return f"{name} has no unpaired electron to start a fishhook from.{hint}"
    hint = " Use rxn.fishhook to move its unpaired electron." if state.singles_on(atom) else ""
    return f"{name} has no lone pair to start an arrow from.{hint}"


def _orders(state: State, atom: int) -> dict[int, int]:
    """Neighbour -> bond order."""
    return {n: state.bonds[bond_key(atom, n)] for n in state.neighbours(atom)}


def _carry_handedness(
    before: State, after: State, arrows: list[Arrow]
) -> dict[int, tuple[int, ...]]:
    kept = {}
    for centre, around in before.handed.items():
        old, new = _orders(before, centre), _orders(after, centre)
        if old == new:
            kept[centre] = around
            continue
        lost, gained = [n for n in old if n not in new], [n for n in new if n not in old]
        others_same = all(old[n] == new[n] for n in old if n in new)
        if len(lost) != 1 or len(gained) != 1 or not others_same:
            continue  # it became flat, or lost a group, so the arrangement is gone
        swapped = tuple(gained[0] if n == lost[0] else n for n in around)
        # A group that shifts with its bonding electrons keeps its arrangement.
        # So does one that swaps partners with the two of them joined, as when a metal lets go
        # of two groups that bond to each other.
        # Otherwise the new bond forms behind the one that breaks, which inverts it.
        migrates = any(
            len(a.source) == 2 and a.new_bond() == (centre, gained[0]) and lost[0] in a.source
            for a in arrows
        )
        partners = bond_key(lost[0], gained[0])
        joined = partners in before.bonds or partners in after.bonds
        kept[centre] = swapped if migrates or joined else mirror(swapped)
    return kept


def _carry_sides(before: State, after: State) -> dict[tuple[int, int], tuple[int, int, bool]]:
    kept = {}
    for key, order in after.bonds.items():
        if order != 2:
            continue
        a, b = key
        if before.bonds.get(key) == 2:
            unchanged = all(set(before.neighbours(x)) == set(after.neighbours(x)) for x in key)
            if key in before.sides and unchanged:
                kept[key] = before.sides[key]
            continue
        if a not in before.handed or b not in before.handed:
            continue
        lost = [set(before.neighbours(x)) - set(after.neighbours(x)) for x in key]
        if len(lost[0]) != 1 or len(lost[1]) != 1:
            continue
        # Both leaving groups are lost at once, so they were on opposite sides (anti), unless
        # they leave together, as H and a metal do. Then they were on the same side (syn).
        gone_a, gone_b = lost[0].pop(), lost[1].pop()
        home = {atom: f for f, atoms in enumerate(after.fragments()) for atom in atoms}
        syn = home[gone_a] == home[gone_b] != home[a]
        high_a = _above(before.handed[a], b, gone_a, up=1.0, facing=1.0)
        high_b = _above(before.handed[b], a, gone_b, up=-1.0, facing=-1.0)
        near_a = next(n for n in after.neighbours(a) if n != b)
        near_b = next(n for n in after.neighbours(b) if n != a)
        together = ((near_a == high_a) == (near_b == high_b)) != syn
        ring = ring_through(after, a, b)
        if ring and len(ring) <= 5:
            # Only a cis double bond fits in a small ring, so it needs no E or Z.
            if together != ((near_a == ring[0]) == (near_b == ring[-1])):
                raise ChemistryError(_wrong_side(after, gone_a, gone_b, syn))
            continue
        kept[key] = (near_a, near_b, together)
    return kept


def _wrong_side(state: State, a: int, b: int, syn: bool) -> str:
    one, two = state.atoms[a].name, state.atoms[b].name
    if syn:
        return (
            f"{one} and {two} leave together here, so they must be on the same face of the ring. "
            "In this molecule they are on opposite faces."
        )
    return (
        f"{one} and {two} leave in one step here, so they must be on opposite faces of the ring. "
        "In this molecule they are on the same face. Remove a different hydrogen, or draw it in "
        "two steps if it really happens that way."
    )


def _check_small_rings(state: State) -> None:
    """Refuse a three-membered ring fused trans onto another small ring, which cannot exist."""
    for a, b in state.bonds:
        if a not in state.handed or b not in state.handed:
            continue
        for tip in set(state.neighbours(a)) & set(state.neighbours(b)):
            without = {key: order for key, order in state.bonds.items() if tip not in key}
            ring = ring_through(replace(state, bonds=without), a, b)
            if not ring or len(ring) > 5 or len(ring) < 2:
                continue
            high_a = _above(state.handed[a], b, tip, up=1.0, facing=1.0)
            high_b = _above(state.handed[b], a, tip, up=1.0, facing=-1.0)
            if (high_a == ring[0]) != (high_b == ring[-1]):
                names = ", ".join(state.atoms[n].name for n in (a, b, tip))
                raise ChemistryError(
                    f"This step would close the small ring {names} across opposite faces of the "
                    "ring it is part of, which is too strained to exist. Check which face the "
                    "reacting groups are on."
                )


def _above(around: tuple[int, ...], partner: int, leaving: int, up: float, facing: float) -> int:
    """Look along a bond with the leaving group pointing ``up``: who is on the viewer's side?"""
    spots = {
        partner: (facing, 0.0, 0.0),
        leaving: (-facing / 3, up, 0.0),
    }
    one, two = (n for n in around if n not in spots)
    spots[one] = (-facing / 3, -up / 2, 0.8)
    spots[two] = (-facing / 3, -up / 2, -0.8)
    return one if anticlockwise([spots[n] for n in around]) else two


def anticlockwise(points: list) -> bool:
    """Whether, seen from the first point, the other three run anticlockwise."""
    first, *rest = (np.asarray(p, dtype=float) for p in points)
    return bool(np.linalg.det([p - first for p in rest]) < 0)


# Two molecules joining at two places at once. They meet face to face, so both new bonds are on
# the same side of each one. Picture them as two parallel sheets seen from above: the ends of
# each chain are at the top and bottom, and the middle of the first chain is on the left.

_INWARD = {"next": (-0.87, -0.5), "inside": (0.87, -0.5), "outside": (0.0, 1.0)}  # long chain
_PAIR = {"next": (0.0, -1.0), "left": (-0.87, 0.5), "right": (0.87, 0.5)}  # double bond


def _added_together(before: State, after: State, step: Step) -> list[State]:
    """``after`` with its new stereocentres filled in: one state for each way to meet.

    The preferred way comes first, followed by its mirror image.
    """
    found = closures(before, step)
    if step.approach and not any(len(c.one) > 1 and len(c.two) > 1 for c in found):
        raise ChemistryError(
            "Endo and exo need two molecules that join at two places at once, as in Diels-Alder."
        )
    options = [after]
    for closure in found:
        one, two = closure.one, closure.two
        if len(one) < len(two):
            one, two = two, one
        # The endo rule is about dienes. When two double bonds close a ring of four, as in
        # metathesis, the groups stay apart instead.
        exo_first = step.approach[0] == "exo" if step.approach else len(one) == 2
        group = step.approach[1] if step.approach else None
        ways = []
        for exo in (exo_first, not exo_first):
            handed = {
                **_face(before, after, step, one, two, up=1, flipped=False, group=None),
                **_face(before, after, step, two, one, up=-1, flipped=exo, group=group),
            }
            ways.append(handed)
            ways.append({centre: mirror(around) for centre, around in handed.items()})
        options = [replace(o, handed={**o.handed, **way}) for way in ways for o in options]
    different: dict[str, State] = {}
    for option in options:
        different.setdefault(option.smiles() if len(options) > 1 else "", option)
    return list(different.values())


def _face(
    before: State,
    after: State,
    step: Step,
    path: list[int],
    partner: list[int],
    up: int,
    flipped: bool,
    group: int | None,
) -> dict[int, tuple[int, ...]]:
    """Handedness of the ends of ``path`` when ``partner`` lands on one face of it."""
    links = [bond_key(a, b) for a, b in zip(path, path[1:])]
    if group is not None and len(path) != 2:
        raise ChemistryError("Endo and exo describe a group on the double bond of two atoms.")
    if not links or not set(links) <= step.changing():
        return {}
    spots: dict[int, dict[int, str]] = {}  # end -> neighbour -> its place in the sheet
    if len(path) == 2:
        a, b = path
        known = _arrangement(before, a, b)
        near_a, near_b = _other_groups(before, a, b), _other_groups(before, b, a)
        if group is not None and group not in (*near_a, *near_b):
            names = [before.atoms[n].name for n in (*near_a, *near_b) if n != UNDRAWN]
            raise ChemistryError(
                f"{before.atoms[group].name} is not attached to the double bond that reacts. "
                f"Choose from {', '.join(names) or 'nothing: it has only hydrogens'}."
            )
        if known is None or len(near_a) != 2 or len(near_b) != 2:
            return {}
        first_a, first_b, together = known
        if not together:
            first_b = next((n for n in near_b if n != first_b), first_b)
        # first_a and first_b are now on the same side of the double bond.
        ranked = max(
            [(_pull(before, n), n == first_a) for n in near_a]
            + [(_pull(before, n), n == first_b) for n in near_b],
            key=lambda r: r[0],
        )
        leads = ranked[1] if group is None else group in (first_a, first_b)
        left, right = ("left", "right") if leads != flipped else ("right", "left")
        for end, inner, first, near in ((a, b, first_a, near_a), (b, a, first_b, near_b)):
            spots[end] = {inner: "next", **{n: left if n == first else right for n in near}}
        shape = _PAIR
    else:
        for end, inner, beyond in (path[:3], path[:-4:-1]):
            known = _arrangement(before, end, inner)
            near = _other_groups(before, end, inner)
            if known is None or len(near) != 2:
                continue
            first, reference, together = known
            inside = together == (reference == beyond)
            spots[end] = {
                inner: "next",
                **{n: "inside" if (n == first) == inside else "outside" for n in near},
            }
        shape = _INWARD

    handed = {}
    for end, places in spots.items():
        index = 0 if end == path[0] else -1
        if len(places) != 3 or not _is_centre(after, end):
            continue
        turned = 1 if index == 0 else -1  # the last end is the first one, upside down
        points = {n: (shape[p][0], turned * shape[p][1], 0.0) for n, p in places.items()}
        if flipped and shape is _INWARD:
            points = {n: (-x, y, z) for n, (x, y, z) in points.items()}
        points[partner[index]] = (0.0, 0.0, float(up))
        around = tuple(points)
        handed[end] = around if anticlockwise([points[n] for n in around]) else mirror(around)
    return handed


def _other_groups(state: State, atom: int, partner: int) -> list[int]:
    """What ``atom`` carries besides ``partner``. Two hydrogens in its label give nothing."""
    near = [n for n in state.neighbours(atom) if n != partner]
    return near + [UNDRAWN] * state.atoms[atom].hydrogens


def _is_centre(state: State, atom: int) -> bool:
    return (
        atom not in state.handed
        and not is_metal(state.atoms[atom].symbol)
        and (len(state.neighbours(atom)) + min(state.atoms[atom].hydrogens, 1) == 4)
    )


def _pull(state: State, atom: int) -> int:
    """How strongly a group prefers to sit under the diene (the endo rule)."""
    if atom == UNDRAWN or state.atoms[atom].symbol == "H":
        return 0
    multiple = [n for n, order in _orders(state, atom).items() if order > 1]
    if any(state.atoms[n].symbol != "C" for n in multiple):
        return 3
    return 2 if multiple else 1


def ring_through(state: State, a: int, b: int) -> list[int] | None:
    """The other atoms of the smallest ring that holds the bond a-b, from a's side to b's."""
    came_from, queue = {a: a}, [a]
    for atom in queue:
        for n in state.neighbours(atom):
            if n not in came_from and {atom, n} != {a, b}:
                came_from[n] = atom
                queue.append(n)
    if b not in came_from:
        return None
    path = [came_from[b]]
    while came_from[path[-1]] != a:
        path.append(came_from[path[-1]])
    return path[::-1]


def _arrangement(state: State, a: int, b: int) -> tuple[int, int, bool] | None:
    """(neighbour of a, neighbour of b, same side?) for a double bond, or None if unknown."""
    key = bond_key(a, b)
    if state.bonds.get(key) != 2:
        return None
    if key in state.sides:
        near_a, near_b, together = state.sides[key]
        return (near_a, near_b, together) if key == (a, b) else (near_b, near_a, together)
    ring = ring_through(state, a, b)
    if ring and len(ring) <= 5:  # a trans double bond does not fit in a small ring
        return ring[0], ring[-1], True
    near_a, near_b = _other_groups(state, a, b), _other_groups(state, b, a)
    if not near_a or not near_b:
        return None
    mol = state.to_mol()
    Chem.SanitizeMol(mol)
    middle = mol.GetBondBetweenAtoms(a, b).GetIdx()
    for place in Chem.FindPotentialStereo(mol):
        if place.type == Chem.StereoType.Bond_Double and place.centeredOn == middle:
            return None  # it could be E or Z, and nobody said which
    return near_a[0], near_b[0], True


def _choose_stereo(
    options: list[State], wanted: dict[tuple[int, ...], str], settled: Collection[int]
) -> State:
    """The first option that can have the labels the author asked for.

    ``settled`` lists the stereocentres that were there before.
    """
    fitting, problem = [], None
    for option in options:
        try:
            fitting.append(_with_labels(option, wanted))
        except ChemistryError as error:
            problem = problem or error
    if problem and not fitting:
        raise problem
    chosen = fitting[0]
    if len(options) > 1 and len(fitting) > 1:
        flipped = {
            c: around if c in settled else mirror(around) for c, around in chosen.handed.items()
        }
        twin = replace(chosen, handed=flipped).smiles()
        if twin != chosen.smiles() and twin in {f.smiles() for f in fitting}:
            everything = {c: mirror(around) for c, around in chosen.handed.items()}
            exact = replace(chosen, handed=everything).smiles() == twin
            chosen = replace(chosen, also="mirror image" if exact else "other isomer")
    return chosen


def _with_labels(state: State, wanted: dict[tuple[int, ...], str]) -> State:
    for place, label in wanted.items():
        name = "-".join(state.atoms[a].name for a in place)
        fixed = state.stereo().get(place)
        if fixed == label:
            continue
        if fixed:
            raise ChemistryError(
                f"The arrows already make {name} {fixed}, so it cannot be {label}."
            )
        options = []
        if len(place) == 1:
            around = state.neighbours(place[0])
            if len(around) + min(state.atoms[place[0]].hydrogens, 1) == 4:
                around = tuple([*around, UNDRAWN][:4])
                options = [
                    replace(state, handed={**state.handed, place[0]: n})
                    for n in (around, mirror(around))
                ]
        elif state.bonds.get(place) == 2:
            options = [
                replace(state, sides={**state.sides, place: (*ends, together)})
                for together in (True, False)
                for ends in [_ends(state, place)]
                if ends
            ]
        match = next((o for o in options if o.stereo().get(place) == label), None)
        if match is None:
            raise ChemistryError(f"{name} is not a place that can be {label} after this step.")
        state = match
    return state


def _ends(state: State, key: tuple[int, int]) -> tuple[int, int] | None:
    found = [[n for n in state.neighbours(x) if x != n and n not in key] for x in key]
    return (found[0][0], found[1][0]) if all(found) else None


def with_likely_sides(state: State) -> State:
    """``state`` with E chosen for double bonds whose arrangement was never said."""
    for key, order in state.bonds.items():
        ends = _ends(state, key)
        if order != 2 or key in state.sides or not ends:
            continue
        ring = ring_through(state, *key)
        if ring and len(ring) <= 5:
            continue
        for together in (False, True):
            trial = replace(state, sides={**state.sides, key: (*ends, together)})
            if trial.stereo().get(key) == "E":
                state = trial
                break
    return state


def _check(state: State) -> None:
    for i, atom in enumerate(state.atoms):
        limit = 18 if is_metal(atom.symbol) else _LIMITS.get(atom.symbol, 12)
        count = state.electrons_around(i)
        if count > limit:
            raise ChemistryError(
                f"This step leaves {atom.name} with {count} electrons around it, and it can hold "
                f"{limit}. Is an arrow missing that breaks one of its bonds?"
            )
    for (a, b), order in state.bonds.items():
        if order > 3:
            raise ChemistryError(
                f"This step makes a bond of order {order} between "
                f"{state.atoms[a].name} and {state.atoms[b].name}."
            )
    # Bromine with ten electrons fits the count above, but no molecule can be written for it.
    try:
        Chem.SanitizeMol(state.to_mol(), Chem.SanitizeFlags.SANITIZE_PROPERTIES)
    except Chem.AtomValenceException as error:
        name = state.atoms[error.cause.GetAtomIdx()].name
        raise ChemistryError(
            f"This step leaves {name} with bonds or electrons that it cannot have. Is an arrow "
            "missing, or does one point at the wrong atom?"
        ) from None
