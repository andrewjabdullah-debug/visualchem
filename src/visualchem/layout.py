"""Where atoms sit on screen. Distances are in bond lengths."""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdDepictor

from .model import UNDRAWN, State, Step, anticlockwise, bond_key, with_likely_sides

APPROACH = 2.1  # distance between two atoms about to bond
CLEARANCE = 1.9  # smallest gap between separate molecules
DIRECTIONS = [math.radians(15 * k) for k in range(24)]

Positions = np.ndarray  # shape (atoms, 3); z > 0 points at the viewer


def unit(angle: float) -> np.ndarray:
    return np.array([math.cos(angle), math.sin(angle)])


def angle_of(vector: np.ndarray) -> float:
    return math.atan2(vector[1], vector[0])


def gap(a: float, b: float) -> float:
    """Smallest angle between two directions."""
    return abs((a - b + math.pi) % (2 * math.pi) - math.pi)


def rotation(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s], [s, c]])


def most_open(taken: list[float], prefer: float = 0.0) -> float:
    """The direction furthest from everything in ``taken``."""
    return max(
        DIRECTIONS,
        key=lambda d: min((gap(d, t) for t in taken), default=math.pi) - 0.01 * gap(d, prefer),
    )


def tetrahedral_hydrogens(state: State, atom: int) -> list[int]:
    """The three drawn hydrogens of a CH3-like centre with one other neighbour."""
    near = state.neighbours(atom)
    hydrogens = [n for n in near if state.atoms[n].symbol == "H" and state.neighbours(n) == [atom]]
    return hydrogens if len(hydrogens) == 3 and len(near) == 4 else []


@dataclass(frozen=True)
class Story:
    """Facts about the whole reaction, so that every step is drawn in the same way."""

    reacting: frozenset[tuple[int, int]]  # bonds that form or break at some point
    ringed: frozenset[tuple[int, int]]  # bonds that are in a ring at some point

    @classmethod
    def of(cls, states: list[State]) -> Story:
        reacting = {
            key
            for old, new in zip(states, states[1:])
            for key in old.bonds.keys() ^ new.bonds.keys()
        }
        ringed = {key for s in states for key in s.bonds if _branch(s, *key) is None}
        return cls(frozenset(reacting), frozenset(ringed))

    def reacts(self, a: int, b: int) -> bool:
        return bond_key(a, b) in self.reacting


def lone_hydrogen(state: State, centre: int, story: Story) -> int | None:
    """The drawn hydrogen of a stereocentre, if it only watches the reaction."""
    near = state.neighbours(centre)
    hydrogens = [
        n for n in near if state.atoms[n].symbol == "H" and state.neighbours(n) == [centre]
    ]
    if centre in state.handed and len(near) == 4 and len(hydrogens) == 1:
        return None if story.reacts(centre, hydrogens[0]) else hydrogens[0]
    return None


def _branch(state: State, start: int, centre: int) -> set[int] | None:
    """Atoms on the far side of a bond, or None if the bond is in a ring."""
    seen, stack = {start}, [start]
    while stack:
        atom = stack.pop()
        for n in state.neighbours(atom):
            if n == centre and atom != start:
                return None
            if n != centre and n not in seen:
                seen.add(n)
                stack.append(n)
    return seen


def _wedge_bond(state: State, centre: int, story: Story) -> int:
    """Which neighbour of a stereocentre to draw on a wedge or dash."""
    hydrogen = lone_hydrogen(state, centre, story)

    def awkwardness(n: int) -> tuple:
        branch = _branch(state, n, centre)
        return (
            state.bonds[bond_key(centre, n)] > 1,
            bond_key(centre, n) in story.ringed,
            n in state.handed,  # a wedge between two stereocentres is ambiguous
            story.reacts(centre, n),
            state.atoms[n].symbol in "CH",
            len(branch or ()),
            n,
        )

    return min((n for n in state.neighbours(centre) if n != hydrogen), key=awkwardness)


def wedges(state: State, where: Positions, story: Story) -> dict[tuple[int, int], int]:
    """(stereocentre, neighbour) -> +1 for a wedge towards the viewer, -1 for a dash."""
    found = {}
    labelled = state.stereo()
    for centre, around in state.handed.items():
        if (centre,) not in labelled or tetrahedral_hydrogens(state, centre):
            continue
        chosen = _wedge_bond(state, centre, story)
        hydrogen = lone_hydrogen(state, centre, story)
        spots = {}
        for n in state.neighbours(centre):
            flat = where[n, :2] - where[centre, :2]
            height = 1.0 if n == chosen else -1.0 if n == hydrogen else 0.0
            spots[n] = np.array([*(flat / np.linalg.norm(flat)), height])
        if UNDRAWN in around:
            spots[UNDRAWN] = -sum(spots.values())
        way = 1 if anticlockwise([spots[n] for n in around]) else -1
        found[(centre, chosen)] = way
        if hydrogen is not None:
            found[(centre, hydrogen)] = -way
    return found


def place(state: State, step: Step | None, before: Positions | None, story: Story) -> Positions:
    """Positions for ``state``, ready for ``step`` to happen next.

    ``before`` holds the previous positions, so that molecules stay where they were.
    """
    xy = np.zeros((len(state.atoms), 2))
    fragments = state.fragments()
    home = {atom: f for f, atoms in enumerate(fragments) for atom in atoms}
    floating = {
        h: centre
        for centre in range(len(state.atoms))
        for h in tetrahedral_hydrogens(state, centre)
    }
    tucked = {lone_hydrogen(state, centre, story): centre for centre in state.handed}
    tucked.pop(None, None)
    solid = [[a for a in atoms if a not in floating and a not in tucked] for atoms in fragments]

    for atoms in solid:
        xy[atoms] = _flat(state, atoms, None if before is None else before[:, :2])

    def turn(f: int, atom: int, now: float, wanted: float) -> None:
        pivot = xy[atom].copy()
        xy[solid[f]] = (xy[solid[f]] - pivot) @ rotation(wanted - now).T + pivot

    # Bring together the molecules that are about to bond.
    groups = [{f} for f in range(len(fragments))]
    placed: set[int] = set()
    for donor, acceptor in _bonds_to_form(state, step):
        fd, fa = home[donor], home[acceptor]
        if fd == fa or any(fd in g and fa in g for g in groups):
            continue
        if fd not in placed or fa in placed:
            way = _approach(state, step, acceptor, xy, story)
            if before is None and fa not in placed:
                turn(fa, acceptor, way, math.pi)
                way = math.pi
            fixed, moving, mover = acceptor, donor, fd
        else:
            way = _approach(state, step, donor, xy, story)
            fixed, moving, mover = donor, acceptor, fa
        turn(mover, moving, _approach(state, step, moving, xy, story), way + math.pi)
        xy[solid[mover]] += xy[fixed] + APPROACH * unit(way) - xy[moving]
        placed |= {fd, fa}
        merged = next(g for g in groups if fd in g) | next(g for g in groups if fa in g)
        groups = [g for g in groups if not g & merged] + [merged]

    members = [[a for f in g for a in solid[f]] for g in groups]
    if before is None:
        # Line the rest up from left to right in the order they were written.
        members.sort(key=lambda atoms: (not any(home[a] in placed for a in atoms), min(atoms)))
        edge = None
        for atoms in members:
            if edge is not None:
                xy[atoms, 0] += edge + CLEARANCE + 0.4 - xy[atoms, 0].min()
            edge = xy[atoms, 0].max()
    _separate(xy, members)

    out = np.zeros((len(state.atoms), 3))
    out[:, :2] = xy
    for centre in set(floating.values()):
        _umbrella(state, centre, out)
    for hydrogen, centre in tucked.items():
        _tuck_in(state, centre, hydrogen, out, story)
    middle = (out[:, :2].max(axis=0) + out[:, :2].min(axis=0)) / 2
    out[:, :2] -= middle
    return out


def _flat(state: State, atoms: list[int], before: np.ndarray | None) -> np.ndarray:
    mol = with_likely_sides(state).to_mol(atoms)
    mol.UpdatePropertyCache(strict=False)
    Chem.FastFindRings(mol)
    Chem.SetConjugation(mol)
    Chem.SetHybridization(mol)  # so that nitriles and azides are drawn straight
    rdDepictor.Compute2DCoords(mol)
    flat = np.array(mol.GetConformer().GetPositions())[:, :2]
    lengths = [
        np.linalg.norm(flat[b.GetBeginAtomIdx()] - flat[b.GetEndAtomIdx()]) for b in mol.GetBonds()
    ]
    if lengths:
        flat = flat / np.mean(lengths)
    flat = flat - flat.mean(axis=0)
    if before is None:
        return _straightened(mol, flat)
    old = before[atoms]
    centre = old.mean(axis=0)
    old = old - centre
    flat = _least_motion(mol, flat, old)
    return _straightened(mol, _aligned(flat, old)) + centre


def _straightened(mol: Chem.Mol, flat: np.ndarray) -> np.ndarray:
    """``flat`` turned slightly, so that bonds sit at the usual multiples of 30 degrees."""
    twelfths = 0j
    for bond in mol.GetBonds():
        way = flat[bond.GetEndAtomIdx()] - flat[bond.GetBeginAtomIdx()]
        twelfths += np.exp(12j * angle_of(way))
    if abs(twelfths) > 1e-6:
        flat = flat @ rotation(-float(np.angle(twelfths)) / 12).T
    return flat


def _aligned(flat: np.ndarray, old: np.ndarray) -> np.ndarray:
    """``flat`` turned (or flipped) to match ``old`` as closely as it can."""
    flat = flat - flat.mean(axis=0)
    u, _, vt = np.linalg.svd(flat.T @ old)
    return flat @ u @ vt


def _least_motion(mol: Chem.Mol, flat: np.ndarray, old: np.ndarray) -> np.ndarray:
    """Swap and flip branches while that brings the drawing nearer to ``old``."""
    near = [[n.GetIdx() for n in atom.GetNeighbors()] for atom in mol.GetAtoms()]
    joined = {(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()}
    loose = np.array(
        [
            [i != j and (i, j) not in joined and (j, i) not in joined for j in range(len(flat))]
            for i in range(len(flat))
        ]
    )

    def branch(start: int, centre: int) -> list[int]:
        seen, stack = {start, centre}, [start]
        while stack:
            for n in near[stack.pop()]:
                if n not in seen:
                    seen.add(n)
                    stack.append(n)
        return sorted(seen - {centre})

    sides = [
        (b.GetBeginAtomIdx(), b.GetEndAtomIdx(), *b.GetStereoAtoms())
        for b in mol.GetBonds()
        if b.GetStereo() != Chem.BondStereo.STEREONONE
    ]

    def arrangement(xy: np.ndarray) -> list[bool]:
        """Which double bonds have their marked neighbours on the same side."""
        out = []
        for a, b, near_a, near_b in sides:
            normal = np.array([-(xy[b] - xy[a])[1], (xy[b] - xy[a])[0]])
            out.append(bool((xy[near_a] - xy[a]) @ normal * ((xy[near_b] - xy[b]) @ normal) > 0))
        return out

    right = arrangement(flat)

    def cost(xy: np.ndarray) -> float:
        if arrangement(xy) != right:
            return math.inf
        apart = np.linalg.norm(xy[:, None] - xy[None], axis=2)
        if loose.any() and apart[loose].min() < 0.6:
            return math.inf
        return float(np.sum((_aligned(xy, old) - old) ** 2))

    best = cost(flat)
    for _ in range(10):
        found = None
        for a, b in [*joined, *((b, a) for a, b in joined)]:
            side = branch(b, a)
            if len(side) < 2 or any(n in side for n in near[a] if n != b):
                continue
            axis = (flat[b] - flat[a]) / np.linalg.norm(flat[b] - flat[a])
            arm = flat[side] - flat[a]
            trial = flat.copy()
            trial[side] = flat[a] + 2 * np.outer(arm @ axis, axis) - arm
            score = cost(trial)
            if score < best - 1e-3:
                best, found = score, trial
        for c, around in enumerate(near):
            if len(around) < 3:
                continue
            for a, b in combinations(around, 2):
                side_a, side_b = branch(a, c), branch(b, c)
                if set(side_a) & set(side_b):
                    continue  # both are in one ring
                turn = angle_of(flat[b] - flat[c]) - angle_of(flat[a] - flat[c])
                trial = flat.copy()
                trial[side_a] = (flat[side_a] - flat[c]) @ rotation(turn).T + flat[c]
                trial[side_b] = (flat[side_b] - flat[c]) @ rotation(-turn).T + flat[c]
                score = cost(trial)
                if score < best - 1e-3:
                    best, found = score, trial
        if found is None:
            break
        flat = found
    return flat


def _bonds_to_form(state: State, step: Step | None) -> list[tuple[int, int]]:
    made = [arrow.new_bond() for arrow in step.arrows] if step else []
    return [pair for pair in made if pair and bond_key(*pair) not in state.bonds]


def _approach(state: State, step: Step, atom: int, xy: np.ndarray, story: Story) -> float:
    """The side of ``atom`` a new bond should come from: open, and behind a leaving group."""
    around = {n: angle_of(xy[n] - xy[atom]) for n in state.neighbours(atom)}
    if tetrahedral_hydrogens(state, atom) or lone_hydrogen(state, atom, story) is not None:
        around = {n: a for n, a in around.items() if state.atoms[n].symbol != "H"}
    others = [
        n
        for n in next(f for f in state.fragments() if atom in f)
        if n != atom and n not in around and state.atoms[n].symbol != "H"
    ]

    def blocked(way: float) -> float:
        """How much the rest of the molecule is in the way, as inside a ring."""
        if not others:
            return 0.0
        path = [xy[atom] + r * unit(way) for r in (0.8, 1.2, 1.7, APPROACH)]
        room = min(float(np.linalg.norm(xy[others] - p, axis=1).min()) for p in path)
        return 4 * max(0.8 - room, 0.0)

    leaving = [
        around[n]
        for arrow in step.arrows
        if len(arrow.source) == 2 and atom in arrow.source
        for n in arrow.source
        if n in around
    ]
    if not leaving:
        return max(
            DIRECTIONS,
            key=lambda d: (
                min((gap(d, a) for a in around.values()), default=math.pi)
                - 0.01 * gap(d, 0.0)
                - blocked(d)
            ),
        )
    return max(
        DIRECTIONS,
        key=lambda d: (
            min(gap(d, a) for a in around.values()) + 0.6 * gap(d, leaving[0]) - blocked(d)
        ),
    )


def _separate(xy: np.ndarray, groups: list[list[int]]) -> None:
    for _ in range(200):
        moved = False
        for i, a in enumerate(groups):
            for b in groups[i + 1 :]:
                apart = np.linalg.norm(xy[a][:, None] - xy[b][None], axis=2).min()
                if apart >= CLEARANCE - 1e-3:
                    continue
                way = xy[b].mean(axis=0) - xy[a].mean(axis=0)
                size = np.linalg.norm(way)
                way = way / size if size > 1e-6 else np.array([1.0, 0.0])
                push = max((CLEARANCE - apart) / 2, 0.02)
                total = len(a) + len(b)
                xy[a] -= way * push * 2 * len(b) / total
                xy[b] += way * push * 2 * len(a) / total
                moved = True
        if not moved:
            return


def _umbrella(state: State, centre: int, out: Positions) -> None:
    """Three hydrogens as a tetrahedron seen side-on: one flat, one wedge, one dash."""
    hydrogens = tetrahedral_hydrogens(state, centre)
    other = next(n for n in state.neighbours(centre) if n not in hydrogens)
    axis = unit(angle_of(out[other, :2] - out[centre, :2]))
    across = np.array([-axis[1], axis[0]])
    if across[1] < -1e-6 or (abs(across[1]) <= 1e-6 and across[0] < 0):
        across = -across
    # The sideways shift must not depend on which way the axis points, or the wedge
    # and dash would swap places when the centre turns inside out.
    along = np.array([across[1], -across[0]])
    for h, (up, shift, depth) in zip(
        hydrogens, [(1.1, 0.0, 0.0), (-1.0, -0.42, 1.0), (-1.0, 0.42, -1.0)]
    ):
        out[h, :2] = out[centre, :2] - 0.36 * axis + up * across + shift * along
        out[h, 2] = depth


def _tuck_in(state: State, centre: int, hydrogen: int, out: Positions, story: Story) -> None:
    """Put a stereocentre's hydrogen beside its wedge bond."""
    partner = _wedge_bond(state, centre, story)
    ways = {
        n: angle_of(out[n, :2] - out[centre, :2]) for n in state.neighbours(centre) if n != hydrogen
    }
    axis = next((ways[n] for n in ways if story.reacts(centre, n) and n != partner), None)
    branch = _branch(state, partner, centre)
    if axis is None or branch is None:
        lean = math.radians(42)
        way = max(
            (ways[partner] + lean, ways[partner] - lean),
            key=lambda w: min(gap(w, a) for n, a in ways.items() if n != partner),
        )
        out[hydrogen, :2] = out[centre, :2] + unit(way)
        return
    # Seen side-on, as in _umbrella. Keeping the pair in the same left-to-right order
    # stops them from crossing when the centre turns inside out.
    across = unit(axis + math.pi / 2)
    if across @ unit(ways[partner]) < 0:
        across = -across
    upward = across if (across[1], across[0]) > (1e-6, 0) else -across
    along = np.array([upward[1], -upward[0]])
    middle = across - 0.36 * unit(axis)
    turn = rotation(angle_of(middle - 0.42 * along) - ways[partner])
    moved = sorted(branch)
    out[moved, :2] = (out[moved, :2] - out[centre, :2]) @ turn.T + out[centre, :2]
    out[hydrogen, :2] = out[centre, :2] + middle + 0.42 * along


def between(state: State, start: Positions, end: Positions, t: float) -> Positions:
    """Positions part-way through a step, turning each molecule rather than squashing it."""
    out = np.array(start) * (1 - t) + np.array(end) * t
    for atoms in state.fragments():
        if len(atoms) < 2:
            continue
        p, q = start[atoms, :2], end[atoms, :2]
        cp, cq = p.mean(axis=0), q.mean(axis=0)
        p, q = p - cp, q - cq
        angle = math.atan2(
            float(np.sum(p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0])), float(np.sum(p * q))
        )
        local = (1 - t) * p + t * (q @ rotation(-angle).T)
        out[atoms, :2] = local @ rotation(angle * t).T + (1 - t) * cp + t * cq
    return out
