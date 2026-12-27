"""The chemistry: atoms, bonds, lone pairs, and what a curved arrow does to them.

Nothing in this module knows about drawing.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, replace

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


def bond_key(a: int, b: int) -> tuple[int, int]:
    return (a, b) if a < b else (b, a)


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
    # Stereocentre -> its four neighbours. Seen from the first, the rest run anticlockwise.
    handed: dict[int, tuple[int, ...]] = field(default_factory=dict)
    # Double bond -> (neighbour of its first atom, neighbour of its second, same side?)
    sides: dict[tuple[int, int], tuple[int, int, bool]] = field(default_factory=dict)

    def neighbours(self, atom: int) -> list[int]:
        return [b if a == atom else a for a, b in self.bonds if atom in (a, b)]

    def pairs_on(self, atom: int) -> list[int]:
        return [pair for pair, owner in self.lone_pairs.items() if owner == atom]

    def electrons_around(self, atom: int) -> int:
        shared = sum(order for key, order in self.bonds.items() if atom in key)
        return 2 * (shared + self.atoms[atom].hydrogens + len(self.pairs_on(atom)))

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
            rd.SetNumExplicitHs(self.atoms[atom].hydrogens)
            rd.SetNoImplicit(True)
            mol.AddAtom(rd)
        kinds = {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE, 3: Chem.BondType.TRIPLE}
        for (a, b), order in self.bonds.items():
            if a in index and b in index:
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
    """One curved arrow: two electrons moving from a lone pair or bond.

    ``source`` is one atom (its lone pair) or two atoms (their bond).
    ``target`` is one atom or two atoms (a bond to form or strengthen).
    """

    source: tuple[int, ...]
    target: tuple[int, ...]
    bend: str | None = None  # "left" or "right" of travel; None picks a side
    order: int | None = None  # the bond order the author wrote, as in "C1=O1"
    pair: int | None = None  # the lone pair used; filled in when applied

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


# Electrons an atom may have around it. Anything not listed can go up to 12.
_LIMITS = {"H": 2, "He": 2, "Li": 8, "Be": 8, "B": 8, "C": 8, "N": 8, "O": 8, "F": 8, "Ne": 8}


def parse(smiles: list[str], show_h: list[str] | str | None = None) -> State:
    """Read reactant SMILES into a starting state."""
    params = Chem.SmilesParserParams()
    params.removeHs = False
    for text in smiles:
        if Chem.MolFromSmiles(text, params) is None:
            raise ChemistryError(f"Could not read the SMILES {text!r}.")
    if not smiles:
        raise ChemistryError("Give at least one reactant as SMILES.")
    combined = Chem.MolFromSmiles(".".join(smiles), params)
    if show_h:
        wanted = [show_h] if isinstance(show_h, str) else list(show_h)
        names = _names(combined)
        chosen = [_find(names, name) for name in wanted]
        combined = Chem.AddHs(combined, onlyOnAtoms=chosen)
    Chem.Kekulize(combined, clearAromaticFlags=True)

    table = Chem.GetPeriodicTable()
    names = _names(combined)
    atoms, charges, lone_pairs = [], [], {}
    for rd in combined.GetAtoms():
        i, symbol = rd.GetIdx(), rd.GetSymbol()
        hydrogens = rd.GetTotalNumHs()
        shared = hydrogens + sum(int(b.GetBondTypeAsDouble()) for b in rd.GetBonds())
        unshared = table.GetNOuterElecs(rd.GetAtomicNum()) - rd.GetFormalCharge() - shared
        if rd.GetNumRadicalElectrons() or unshared % 2:
            raise ChemistryError(
                f"{names[i]} has an unpaired electron. Radicals are not supported yet."
            )
        atoms.append(Atom(symbol, names[i], hydrogens))
        charges.append(rd.GetFormalCharge())
        for _ in range(max(unshared, 0) // 2):
            lone_pairs[len(lone_pairs)] = i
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
    return State(tuple(atoms), tuple(charges), bonds, lone_pairs, handed, sides)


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
    """Turn "O1", "O1 lone pair", "C1-Br1" or "C1-Br1 bond" into atom indexes."""
    core = text.strip()
    for suffix in ("lone pair", "bond"):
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
    """Move the electrons. Returns the new state and the step with lone pairs assigned."""
    names = [atom.name for atom in state.atoms]
    charges = list(state.charges)
    bonds = dict(state.bonds)
    lone_pairs = dict(state.lone_pairs)
    unused = dict(state.lone_pairs)
    next_pair = max(lone_pairs, default=-1) + 1
    done = []

    def label(place: tuple[int, ...]) -> str:
        return "-".join(names[a] for a in place)

    def weaken(a: int, b: int) -> None:
        key = bond_key(a, b)
        if not bonds.get(key):
            raise ChemistryError(f"There is no {label((a, b))} bond for an arrow to start from.")
        bonds[key] -= 1

    def strengthen(a: int, b: int) -> None:
        key = bond_key(a, b)
        bonds[key] = bonds.get(key, 0) + 1

    for arrow in step.arrows:
        made = arrow.new_bond()
        if arrow.order and state.bonds.get(bond_key(*arrow.source)) != arrow.order:
            kind = {2: "double", 3: "triple"}[arrow.order]
            raise ChemistryError(
                f"{label(arrow.source)} is not a {kind} bond at this point. "
                "print(rxn.bonds) lists the starting bonds."
            )
        if len(arrow.source) == 1:
            atom = arrow.source[0]
            pair = next((p for p, owner in unused.items() if owner == atom), None)
            if pair is None:
                raise ChemistryError(f"{names[atom]} has no lone pair to start an arrow from.")
            if made is None or made[0] == made[1]:
                raise ChemistryError(
                    f"An arrow from the {names[atom]} lone pair must point to another atom, "
                    f"or to a bond that includes {names[atom]}."
                )
            del unused[pair], lone_pairs[pair]
            strengthen(*made)
            charges[made[0]] += 1
            charges[made[1]] -= 1
            done.append(replace(arrow, pair=pair))
        elif len(arrow.target) == 1:
            end = arrow.target[0]
            if end not in arrow.source:
                a, b = (names[i] for i in arrow.source)
                raise ChemistryError(
                    f"The {label(arrow.source)} electrons could reach {names[end]} from either "
                    f"end. Point the arrow at the new bond instead: '{a}-{names[end]}' or "
                    f"'{b}-{names[end]}'."
                )
            weaken(*arrow.source)
            lone_pairs[next_pair] = end
            other = next(a for a in arrow.source if a != end)
            charges[end] -= 1
            charges[other] += 1
            done.append(replace(arrow, pair=next_pair))
            next_pair += 1
        else:
            if made is None:
                raise ChemistryError(
                    f"The bonds {label(arrow.source)} and {label(arrow.target)} must share "
                    "exactly one atom."
                )
            weaken(*arrow.source)
            strengthen(*made)
            left_behind = next(a for a in arrow.source if a != made[0])
            charges[left_behind] += 1
            charges[made[1]] -= 1
            done.append(arrow)

    bonds = {key: order for key, order in bonds.items() if order}
    after = State(state.atoms, tuple(charges), bonds, lone_pairs)
    _check(after)
    after = replace(
        after, handed=_carry_handedness(state, after, done), sides=_carry_sides(state, after)
    )
    after = _choose_stereo(after, step.stereo)
    return after, Step(done, step.caption, step.stereo)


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
        # Otherwise the new bond forms behind the one that breaks, which inverts it.
        migrates = any(
            len(a.source) == 2 and a.new_bond() == (centre, gained[0]) and lost[0] in a.source
            for a in arrows
        )
        kept[centre] = swapped if migrates else mirror(swapped)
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
        # Both leaving groups are lost at once, so they were on opposite sides (anti).
        high_a = _above(before.handed[a], b, lost[0].pop(), up=1.0, facing=1.0)
        high_b = _above(before.handed[b], a, lost[1].pop(), up=-1.0, facing=-1.0)
        near_a = next(n for n in after.neighbours(a) if n != b)
        near_b = next(n for n in after.neighbours(b) if n != a)
        kept[key] = (near_a, near_b, (near_a == high_a) == (near_b == high_b))
    return kept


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


def _choose_stereo(state: State, wanted: dict[tuple[int, ...], str]) -> State:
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
        for together in (False, True):
            trial = replace(state, sides={**state.sides, key: (*ends, together)})
            if trial.stereo().get(key) == "E":
                state = trial
                break
    return state


def _check(state: State) -> None:
    for i, atom in enumerate(state.atoms):
        limit = _LIMITS.get(atom.symbol, 12)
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
