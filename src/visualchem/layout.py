"""Where atoms sit on screen. Distances are in bond lengths."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from itertools import combinations, product

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdDepictor

from .model import (
    UNDRAWN,
    Closure,
    State,
    Step,
    anticlockwise,
    apply_step,
    bond_key,
    chain,
    closures,
    is_metal,
    with_likely_sides,
)

APPROACH = 2.1  # distance between two atoms about to bond
CLEARANCE = 1.9  # smallest gap between separate molecules
OPENING = 1.7  # distance between two ends of one molecule that are about to bond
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

    @classmethod
    def of(cls, states: list[State]) -> Story:
        reacting = {
            key
            for old, new in zip(states, states[1:])
            for key in old.bonds.keys() ^ new.bonds.keys()
        }
        return cls(frozenset(reacting))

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
            branch is None,  # the bond is in a ring
            n in state.handed,  # a wedge between two stereocentres is ambiguous
            # An atom that bridges two stereocentres, as in an epoxide or norbornene, is the
            # clearest place to show which face it is on.
            sum(m in state.handed for m in state.neighbours(n)) < 2,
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


def place(
    state: State,
    step: Step | None,
    before: Positions | None,
    story: Story,
    later: Sequence[Step] = (),
) -> Positions:
    """Positions for ``state``, ready for ``step`` to happen next.

    ``before`` holds the previous positions, so that molecules stay where they were.
    ``later`` holds the steps after ``step``, so that a chain can curl up in good time.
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

    meetings = [
        c for c in (closures(state, step) if step else []) if _all_in(solid, [*c.one, *c.two])
    ]
    curls: dict[int, tuple[list[int], bool]] = {}  # fragment -> (chain, does it close?)
    for closure in meetings:
        for path in (closure.one, closure.two):
            curls[home[path[0]]] = (path, False)
    for a, b, path in _ring_closures(state, step, later):
        if len(curls.get(home[a], ([], False))[0]) < 2 and _all_in(solid, path):
            curls[home[a]] = (path, True)

    for f, atoms in enumerate(solid):
        old = None if before is None else before[:, :2]
        path, closes = curls.get(f, ([], False))
        xy[atoms] = _flat(state, atoms, old, path)
        if len(path) > 2:
            _curl(state, xy, path, closes)
            if closes:
                _turn_out_leaving_groups(state, step, xy, path)
                _make_room(state, xy, atoms, path)
            centred = xy[atoms] - xy[atoms].mean(axis=0)
            if old is not None:
                middle = old[atoms].mean(axis=0)
                xy[atoms] = _aligned(centred, old[atoms] - middle) + middle

    def turn(f: int, atom: int, now: float, wanted: float) -> None:
        pivot = xy[atom].copy()
        xy[solid[f]] = (xy[solid[f]] - pivot) @ rotation(wanted - now).T + pivot

    # Bring together the molecules that are about to bond.
    groups = [{f} for f in range(len(fragments))]
    placed: set[int] = set()
    for closure in meetings:
        f1, f2 = home[closure.one[0]], home[closure.two[0]]
        if f1 in placed or f2 in placed:
            continue
        _dock(state, step, closure, xy, solid[f1], solid[f2], story, before is None)
        placed |= {f1, f2}
        groups = [g for g in groups if not g & {f1, f2}] + [{f1, f2}]
    for donor, acceptor in step.new_bonds(state) if step else []:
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
        settled = [a for f in placed - {mover} | {home[fixed]} for a in solid[f]]
        xy[solid[mover]] = _clear_of(xy, settled, solid[mover], fixed, moving)
        placed |= {fd, fa}
        merged = next(g for g in groups if fd in g) | next(g for g in groups if fa in g)
        groups = [g for g in groups if not g & merged] + [merged]

    members = [[a for f in g for a in solid[f]] for g in groups]
    if before is not None:
        for group, atoms in zip(groups, members):
            if len(group) > 1:
                xy[atoms] = _least_travel(xy[atoms], before[atoms, :2])
    if before is None:
        # Line the rest up from left to right in the order they were written.
        members.sort(key=lambda atoms: (not any(home[a] in placed for a in atoms), min(atoms)))
        edge = None
        for atoms in members:
            if edge is not None:
                xy[atoms, 0] += edge + CLEARANCE + 0.4 - xy[atoms, 0].min()
            edge = xy[atoms, 0].max()
    if before is not None:
        _keep_rings_facing(state, step, xy, before[:, :2])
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


def _clear_of(
    xy: np.ndarray, settled: list[int], mover: list[int], fixed: int, moving: int
) -> np.ndarray:
    """Where to put a molecule that comes in to bond, so that the rest of it has room.

    It may come in from up to 60 degrees to one side, stop a little short, and be either way up.
    """
    way = angle_of(xy[moving] - xy[fixed])
    bonding = np.array([[a == fixed and b == moving for b in mover] for a in settled])
    best, least = xy[mover], math.inf
    for lean, back in product((0, 30, -30, 60, -60), (0.0, 0.4, 0.8)):
        turned = (xy[mover] - xy[fixed]) @ rotation(math.radians(lean)).T
        along = unit(way + math.radians(lean))
        for shape in (turned, 2 * np.outer(turned @ along, along) - turned):
            spots = shape + back * along + xy[fixed]
            gaps = np.linalg.norm(xy[settled][:, None] - spots[None], axis=2)
            tight = np.maximum(CLEARANCE - gaps, 0.0)[~bonding]
            cost = float(np.sum(tight**2)) + abs(lean) / 300 + back / 4
            if cost < least - 1e-6:
                best, least = spots, cost
    return best


def _all_in(groups: list[list[int]], atoms: list[int]) -> bool:
    return set(atoms) <= {a for group in groups for a in group}


def _ring_closures(
    state: State, step: Step | None, later: Sequence[Step]
) -> list[tuple[int, int, list[int]]]:
    """(atom, atom, chain between them) for bonds that will join two ends of one molecule."""
    found = []
    now = state
    for upcoming in [step, *later] if step else []:
        for a, b in upcoming.new_bonds(now):
            # By then the two ends may have come apart, as when an enzyme carries H+ away from
            # one atom and later gives it to another. That closes no ring.
            path = chain(now, upcoming, a, b)
            if len(path) > 2 and all(bond_key(*ends) in state.bonds for ends in zip(path, path[1:])):
                found.append((a, b, path))
        now, _ = apply_step(now, upcoming)
    return found


def _curl(state: State, xy: np.ndarray, path: list[int], closes: bool) -> None:
    """Bend a chain round into the shape of the ring it is about to be part of.

    If the chain ``closes`` on itself, its two ends are left a little apart.
    """

    def side(i: int, j: int, k: int) -> float:
        """Which side of the line from path[i] to path[j] path[k] is on."""
        along, off = xy[path[j]] - xy[path[i]], xy[path[k]] - xy[path[i]]
        return float(along[0] * off[1] - along[1] * off[0])

    if closes:
        for one, centre, two in zip(path, path[1:], path[2:]):
            _make_neighbours(state, xy, one, centre, two)
    for i in range(1, len(path) - 2):
        a, b = path[i], path[i + 1]
        far = _branch(state, b, a)
        if far is None or bond_key(a, b) in state.sides:
            continue
        if side(i, i + 1, i - 1) * side(i, i + 1, i + 2) < 0:
            moved = sorted(far)
            xy[moved] = _mirrored(xy[moved], xy[a], xy[b])
    if not closes:
        return

    def opened(angle: float) -> np.ndarray:
        """The chain with the angle at every flexible corner widened."""
        out = xy.copy()
        for i in range(1, len(path) - 1):
            last, here, following = path[i - 1], path[i], path[i + 1]
            ahead, behind = _branch(state, following, here), _branch(state, last, here)
            if ahead is None and behind is None:
                continue
            way = 1 if side(i - 1, i, i + 1) < 0 else -1
            turns = [(ahead, way * angle)] if ahead is not None else [(behind, -way * angle)]
            for n in state.neighbours(here):
                extra = _branch(state, n, here)
                if n not in (last, following) and extra is not None and ahead and behind:
                    turns.append((extra, way * angle / 2))
            for atoms, by in turns:
                moved = sorted(atoms)
                out[moved] = (out[moved] - out[here]) @ rotation(by).T + out[here]
        return out

    def misfit(angle: float) -> float:
        out = opened(angle)
        gap_now = float(np.linalg.norm(out[path[0]] - out[path[-1]]))
        return abs(gap_now - OPENING) + 0.1 * abs(angle)

    now = float(np.linalg.norm(xy[path[0]] - xy[path[-1]]))
    if len(path) > 5 or not OPENING - 0.1 <= now <= 2.2:
        xy[:] = opened(min(np.radians(np.arange(-30, 61, 1.0)), key=misfit))
        # Set the gap upright or level.
        across = angle_of(xy[path[-1]] - xy[path[0]])
        whole = sorted(next(f for f in state.fragments() if path[0] in f))
        by = round(across / (math.pi / 2)) * (math.pi / 2) - across
        xy[whole] = (xy[whole] - xy[path[0]]) @ rotation(by).T + xy[path[0]]


def _make_neighbours(state: State, xy: np.ndarray, one: int, centre: int, two: int) -> None:
    """Bring two groups that are about to bond side by side on the atom they share."""

    def way(n: int) -> float:
        return angle_of(xy[n] - xy[centre])

    around = state.neighbours(centre)
    free = {n: _branch(state, n, centre) for n in around}
    if gap(way(one), way(two)) < 2.2 or free[two] is None:
        return

    def swing(n: int, by: float) -> None:
        moved = sorted(free[n])
        xy[moved] = (xy[moved] - xy[centre]) @ rotation(by).T + xy[centre]

    others = [n for n in around if n not in (one, two) and free[n] is not None]
    if others:
        near = min(others, key=lambda n: gap(way(n), way(one)))
        by = way(near) - way(two)
        swing(two, by)
        swing(near, -by)
    elif len(around) == 2 and is_metal(state.atoms[centre].symbol):
        swing(two, math.radians(60))


def _turn_out_leaving_groups(
    state: State, step: Step | None, xy: np.ndarray, path: list[int]
) -> None:
    """Point a leaving group away from the end of the chain that will push it out."""
    broken = {
        bond_key(*arrow.source)
        for arrow in (step.arrows if step else [])
        if len(arrow.source) == 2 and state.bonds.get(bond_key(*arrow.source)) == 1
    }
    for end, inner, attacker in ((path[0], path[1], path[-1]), (path[-1], path[-2], path[0])):
        groups = [n for n in state.neighbours(end) if n != inner]
        leaving = [n for n in groups if bond_key(n, end) in broken]
        branches = {n: _branch(state, n, end) for n in groups}
        if len(leaving) != 1 or len(groups) > 2 or None in branches.values():
            continue
        inward = angle_of(xy[inner] - xy[end])
        slots = sorted(
            (inward + 2 * math.pi / 3, inward - 2 * math.pi / 3),
            key=lambda way: -gap(way, angle_of(xy[attacker] - xy[end])),
        )
        for n, way in zip(sorted(groups, key=lambda n: n != leaving[0]), slots):
            moved = sorted(branches[n])
            by = way - angle_of(xy[n] - xy[end])
            xy[moved] = (xy[moved] - xy[end]) @ rotation(by).T + xy[end]


def _dock(
    state: State,
    step: Step,
    closure: Closure,
    xy: np.ndarray,
    one: list[int],
    two: list[int],
    story: Story,
    fresh: bool,
) -> None:
    """Turn two molecules face to face, so that both of their new bonds are short and uncrossed."""

    def opening(path: list[int], atoms: list[int]) -> float:
        """The direction in which a chain faces its partner."""
        if len(path) == 1:
            return _approach(state, step, path[0], xy, story)
        ends = xy[path[-1]] - xy[path[0]]
        normal = unit(angle_of(ends) + math.pi / 2)
        body = path[1:-1] or [a for a in atoms if a not in path]
        lean = (xy[body].mean(axis=0) - middle(path)) @ normal if body else 0.0
        return angle_of(-normal if lean > 1e-6 else normal)

    def middle(path: list[int]) -> np.ndarray:
        return (xy[path[0]] + xy[path[-1]]) / 2

    def turn(atoms: list[int], about: np.ndarray, by: float) -> None:
        xy[atoms] = (xy[atoms] - about) @ rotation(by).T + about

    still, moving, fixed, mover = closure.one, closure.two, one, two
    if not fresh and len(two) > len(one):
        still, moving, fixed, mover = moving, still, mover, fixed
    way = opening(still, fixed)
    if fresh:
        turn(fixed, middle(still), -way)
        way = 0.0
    turn(mover, middle(moving), way + math.pi - opening(moving, mover))
    xy[mover] += middle(still) - middle(moving)
    along, across = unit(way), unit(way + math.pi / 2)
    if ((xy[still[-1]] - xy[still[0]]) @ across) * ((xy[moving[-1]] - xy[moving[0]]) @ across) < 0:
        off = (xy[mover] - middle(moving)) @ across
        xy[mover] -= 2 * np.outer(off, across)

    pairs = {(still[0], moving[0]), (still[-1], moving[-1])}
    bonding = np.array([[(a, b) in pairs for b in mover] for a in fixed])
    for distance in np.arange(1.7, 8.0, 0.1):
        spots = xy[mover] + distance * along
        apart = np.linalg.norm(xy[fixed][:, None] - spots[None], axis=2)
        if apart[bonding].min() >= 1.8 and apart[~bonding].min(initial=9.0) >= 1.5:
            break
    xy[mover] = spots


def _mirrored(points: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``points`` reflected across the line from ``a`` to ``b``."""
    axis = (b - a) / np.linalg.norm(b - a)
    arm = points - a
    return a + 2 * np.outer(arm @ axis, axis) - arm


def _flat(state: State, atoms: list[int], before: np.ndarray | None, path: list[int]) -> np.ndarray:
    """One molecule on its own. ``path`` is a chain that will be curled up afterwards."""
    likely = with_likely_sides(state)
    bends = {bond_key(a, b) for a, b in zip(path[1:-1], path[2:-1])} - state.sides.keys()
    likely = replace(likely, sides={k: v for k, v in likely.sides.items() if k not in bends})
    mol = likely.to_mol(atoms)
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
        return _straightened(mol, _least_motion(mol, flat, None))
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


def _least_motion(mol: Chem.Mol, flat: np.ndarray, old: np.ndarray | None) -> np.ndarray:
    """Swap and flip branches while that brings the drawing nearer to ``old``.

    It also moves branches that lie on top of each other apart. Without ``old``, that is all.
    """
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
    rings = [list(ring) for ring in mol.GetRingInfo().AtomRings()]

    def cost(xy: np.ndarray) -> float:
        if arrangement(xy) != right:
            return math.inf
        apart = np.linalg.norm(xy[:, None] - xy[None], axis=2)
        if loose.any() and apart[loose].min() < 0.6:
            return math.inf
        crowded = 25 * float(np.sum(np.maximum(0.9 - apart[loose], 0.0) ** 2))
        if old is None:
            return crowded
        moved = _aligned(xy, old)
        over = sum(_turned_over(old[ring], moved[ring]) for ring in rings)
        return float(np.sum((moved - old) ** 2)) + 8 * over + crowded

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


def _least_travel(flat: np.ndarray, old: np.ndarray) -> np.ndarray:
    """A lined-up group turned or flipped as a whole, so that its atoms have the least way to go.

    It stays as it is unless turning it saves a good part of the journey.
    """
    middle = old.mean(axis=0)
    centred = flat - flat.mean(axis=0)
    poses = [flat]
    for shape in (centred, centred * [1, -1]):
        poses += [shape @ rotation(math.radians(30 * k)).T + middle for k in range(12)]
    costs = [float(np.sum((pose - old) ** 2)) for pose in poses]
    best = int(np.argmin(costs))
    return poses[best] if costs[best] < 0.35 * costs[0] else flat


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


class Motion:
    """Positions part-way through a step.

    Rings turn rather than get squashed, bonds swing round at their own length, and molecules
    steer clear of each other.
    """

    def __init__(self, state: State, start: Positions, end: Positions) -> None:
        """``state`` is the one after the step."""
        self.start, self.end = np.array(start), np.array(end)
        self.groups = state.fragments()
        self.plans = {atoms[0]: self._plan(state, atoms) for atoms in self.groups}
        self.swings: dict[int, np.ndarray] = {}
        self.swings = self._detours()

    def at(self, t: float) -> Positions:
        out = self.start * (1 - t) + self.end * t
        for atoms in self.groups:
            goal = out[atoms, :2].mean(axis=0)
            swing = self.swings.get(atoms[0])
            if swing is not None:
                goal = goal + math.sin(math.pi * t) * swing
            for link, piece, angle in self.plans[atoms[0]]:
                p, q = self.start[piece, :2], self.end[piece, :2]
                if link:
                    a, b, turn = link
                    way = self.start[b, :2] - self.start[a, :2]
                    far = np.linalg.norm(self.end[b, :2] - self.end[a, :2])
                    near = max(float(np.linalg.norm(way)), 1e-6)
                    anchor = out[a, :2] + rotation(turn * t) @ way * (1 + t * (far / near - 1))
                    p, q = p - self.start[b, :2], q - self.end[b, :2]
                else:
                    anchor = goal
                    p, q = p - p.mean(axis=0), q - q.mean(axis=0)
                local = (1 - t) * p + t * (q @ rotation(-angle).T)
                out[piece, :2] = local @ rotation(angle * t).T + anchor
            out[atoms, :2] += goal - out[atoms, :2].mean(axis=0)
        return out

    def _plan(self, state: State, atoms: list[int]) -> list[tuple]:
        """(bond to swing round, the atoms it carries as one piece, how far they turn).

        Pieces are single atoms and ring systems, listed from the middle of the molecule out.
        """

        def turn(p: np.ndarray, q: np.ndarray, like: float) -> float:
            """The angle from ``p`` to ``q``, going round the same way as ``like``."""
            if len(p) > 1:
                p, q = p - p.mean(axis=0), q - q.mean(axis=0)
            angle = math.atan2(
                float(np.sum(p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0])), float(np.sum(p * q))
            )
            return angle + 2 * math.pi * round((like - angle) / (2 * math.pi))

        start, end = self.start[:, :2], self.end[:, :2]
        pieces = _pieces(state, atoms)
        whole = turn(start[atoms], end[atoms], 0.0) if len(atoms) > 1 else 0.0
        first = max(pieces, key=len)
        plan = [(None, first, turn(start[first], end[first], whole) if len(first) > 1 else whole)]
        done = set(first)
        for _, piece, angle in plan:  # grows as it goes
            for a in piece:
                for b in state.neighbours(a):
                    if b in done:
                        continue
                    carried = next(p for p in pieces if b in p)
                    by = turn(start[[b]] - start[[a]], end[[b]] - end[[a]], angle)
                    own = turn(start[carried], end[carried], by) if len(carried) > 1 else by
                    plan.append(((a, b, by), carried, own))
                    done |= set(carried)
        return plan

    def _detours(self) -> dict[int, np.ndarray]:
        """How far each molecule swings out halfway, by its first atom."""
        times = np.linspace(0, 1, 21)
        plain = [self.at(t)[:, :2] for t in times]
        found: dict[int, np.ndarray] = {}

        def clash(a: list[int], b: list[int]) -> float:
            """How far two molecules run into each other, beyond how they start and finish."""
            swing = found.get(a[0], np.zeros(2)) - found.get(b[0], np.zeros(2))
            gaps = []
            for t, xy in zip(times, plain):
                way = xy[a][:, None] - xy[b][None] + math.sin(math.pi * t) * swing
                gaps.append(float(np.linalg.norm(way, axis=2).min()))
            return max(min(1.1, gaps[0], gaps[-1]) - min(gaps), 0.0)

        # The molecule with fewer atoms makes way.
        for mover in sorted(self.groups, key=len):
            others = [g for g in self.groups if g is not mover]
            if sum(clash(mover, g) for g in others) < 0.2:
                continue
            way = self.end[mover, :2].mean(axis=0) - self.start[mover, :2].mean(axis=0)
            if np.linalg.norm(way) < 0.3:
                continue
            across = np.array([-way[1], way[0]]) / np.linalg.norm(way)
            if across[1] < 0:
                across = -across

            def cost(size: float, mover=mover, across=across, others=others) -> float:
                found[mover[0]] = size * across
                return sum(clash(mover, g) for g in others) + 0.02 * abs(size)

            sizes = [0.0, 1.0, -1.0, 1.5, -1.5, 2.0, -2.0, 2.5, -2.5]
            found[mover[0]] = min(sizes, key=cost) * across
        return {atom: swing for atom, swing in found.items() if swing.any()}


def _pieces(state: State, atoms: list[int]) -> list[list[int]]:
    """The parts of a molecule that move as one: ring systems, and every other atom alone."""
    ringed = {key for key in state.bonds if key[0] in atoms and _branch(state, *key) is None}
    left, found = set(atoms), []
    while left:
        stack = [min(left)]
        piece = set(stack)
        while stack:
            atom = stack.pop()
            for n in state.neighbours(atom):
                if n not in piece and bond_key(atom, n) in ringed:
                    piece.add(n)
                    stack.append(n)
        left -= piece
        found.append(sorted(piece))
    return found


def _turned_over(old: np.ndarray, new: np.ndarray) -> bool:
    """Whether a ring faces the other way, as if it had been picked up and flipped."""
    return float(np.linalg.det((old - old.mean(axis=0)).T @ (new - new.mean(axis=0)))) < -1e-6


def _keep_rings_facing(state: State, step: Step | None, xy: np.ndarray, before: np.ndarray) -> None:
    """Undo flips of rings where the drawing allows it, since a flip looks like a squash."""
    held = [a for pair in (step.new_bonds(state) if step else []) for a in pair]
    for atoms in state.fragments():
        for piece in _pieces(state, atoms):
            if len(piece) < 3 or not _turned_over(before[piece], xy[piece]):
                continue
            for b in piece:
                for a in state.neighbours(b):
                    far = None if a in piece else _branch(state, b, a)
                    if far is None or not _turned_over(before[piece], xy[piece]):
                        continue
                    trial, moved = xy.copy(), sorted(far)
                    trial[moved] = _mirrored(xy[moved], xy[a], xy[b])
                    if np.abs(trial[held] - xy[held]).max(initial=0) < 0.1 and (
                        _crowding(state, trial) <= _crowding(state, xy) + 0.01
                    ):
                        xy[:] = trial


def _crowding(state: State, xy: np.ndarray, atoms: list[int] | None = None) -> float:
    """How much atoms that are not bonded sit on top of each other."""
    atoms = list(range(len(xy))) if atoms is None else atoms
    apart = np.linalg.norm(xy[atoms][:, None] - xy[atoms][None], axis=2)
    index = {a: i for i, a in enumerate(atoms)}
    for a, b in state.bonds:
        if a in index and b in index:
            apart[index[a], index[b]] = apart[index[b], index[a]] = 9.0
    np.fill_diagonal(apart, 9.0)
    return float(np.sum(np.maximum(0.9 - apart, 0.0) ** 2))


def _make_room(state: State, xy: np.ndarray, atoms: list[int], path: list[int]) -> None:
    """Swap or flip side groups of a curled chain that landed on other atoms."""
    double = {a for key, order in state.bonds.items() if order > 1 for a in key}
    for _ in range(6):
        now = _crowding(state, xy, atoms)
        if now < 0.05:
            return
        trials = []
        for centre in atoms:
            free = {}
            for n in state.neighbours(centre):
                far = _branch(state, n, centre)
                if n in atoms and far is not None and not far & set(path):
                    free[n] = sorted(far & set(atoms))
            for n, moved in free.items():
                if state.bonds[bond_key(n, centre)] == 1 and len(moved) > 1:
                    trial = xy.copy()
                    trial[moved] = _mirrored(xy[moved], xy[centre], xy[n])
                    trials.append(trial)
            for a, b in combinations(free, 2) if centre not in double else ():
                by = angle_of(xy[b] - xy[centre]) - angle_of(xy[a] - xy[centre])
                trial = xy.copy()
                for moved, turn in ((free[a], by), (free[b], -by)):
                    trial[moved] = (xy[moved] - xy[centre]) @ rotation(turn).T + xy[centre]
                trials.append(trial)
        best = min(trials, key=lambda trial: _crowding(state, trial, atoms), default=None)
        if best is None or _crowding(state, best, atoms) > now - 0.01:
            return
        xy[:] = best
