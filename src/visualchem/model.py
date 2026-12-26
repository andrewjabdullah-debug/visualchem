"""The chemistry: atoms, bonds, lone pairs, and what a curved arrow does to them.

Nothing in this module knows about drawing.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, replace

from rdkit import Chem


class ChemistryError(ValueError):
    """An input or a curved arrow that does not make chemical sense."""


@dataclass(frozen=True)
class Atom:
    symbol: str
    name: str  # unique within the reaction, such as "C1"
    hydrogens: int  # hydrogens written in the label rather than drawn as atoms


def bond_key(a: int, b: int) -> tuple[int, int]:
    return (a, b) if a < b else (b, a)


@dataclass(frozen=True)
class State:
    """Every atom in the reaction at one moment."""

    atoms: tuple[Atom, ...]
    charges: tuple[int, ...]
    bonds: dict[tuple[int, int], int]  # (atom, atom) -> order
    lone_pairs: dict[int, int]  # pair id -> atom that owns it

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
        return mol.GetMol()

    def smiles(self) -> str:
        """Canonical SMILES, with hydrogens folded back in."""
        mol = Chem.RemoveHs(self.to_mol())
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


# Electrons an atom may have around it. Anything not listed can go up to 12.
_LIMITS = {"H": 2, "He": 2, "Li": 8, "Be": 8, "B": 8, "C": 8, "N": 8, "O": 8, "F": 8, "Ne": 8}


def parse(smiles: list[str], show_h: list[str] | str | None = None) -> State:
    """Read reactant SMILES into a starting state."""
    params = Chem.SmilesParserParams()
    params.removeHs = False
    combined = None
    for text in smiles:
        mol = Chem.MolFromSmiles(text, params)
        if mol is None:
            raise ChemistryError(f"Could not read the SMILES {text!r}.")
        combined = mol if combined is None else Chem.CombineMols(combined, mol)
    if combined is None:
        raise ChemistryError("Give at least one reactant as SMILES.")

    combined = Chem.Mol(combined)
    Chem.SanitizeMol(combined)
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
    return State(tuple(atoms), tuple(charges), bonds, lone_pairs)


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
    return after, Step(done, step.caption)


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
