"""Drawing a mechanism with Manim."""

from __future__ import annotations

import math
import shutil
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from itertools import permutations
from pathlib import Path

import manimpango
import numpy as np
from manim import (
    DOWN,
    UP,
    Animation,
    Circle,
    Dot,
    FadeIn,
    FadeOut,
    Line,
    Polygon,
    Scene,
    Text,
    VGroup,
    VMobject,
    linear,
    smooth,
    tempconfig,
)

from . import layout
from .layout import angle_of, gap, most_open, unit
from .model import Arrow, State, Step, bond_key, is_metal, ring_through


@dataclass(frozen=True)
class Theme:
    background: str
    ink: str
    quiet: str
    arrow: str
    pair: str
    single: str
    stereo: str
    atoms: dict[str, str]


THEMES = {
    "dark": Theme(
        background="#11151C",
        ink="#F2F4F8",
        quiet="#AEB7C6",
        arrow="#FFD24A",
        pair="#8FD3FF",
        single="#FF8AC2",
        stereo="#D0A8FF",
        atoms={
            "O": "#FF6B63", "N": "#7AA2FF", "F": "#7EE0A3", "Cl": "#6FDB7C", "Br": "#F0915A",
            "I": "#C58BFF", "S": "#FFE066", "P": "#FFB057", "B": "#FFB3A7",
            "metal": "#5FD6CF",
        },
    ),
    "light": Theme(
        background="#FFFFFF",
        ink="#1B1F27",
        quiet="#5A6372",
        arrow="#C2185B",
        pair="#1769C2",
        single="#D6246E",
        stereo="#7A3FC0",
        atoms={
            "O": "#D32F2F", "N": "#2F54D3", "F": "#1C8C4A", "Cl": "#1C8C3A", "Br": "#A8481A",
            "I": "#7B2FBF", "S": "#927200", "P": "#C26100", "B": "#B4574A",
            "metal": "#0B7A75",
        },
    ),
}  # fmt: skip

# Sizes, in bond lengths
CAP = 0.33  # height of a capital letter
LABEL = 0.27  # clear space around a labelled atom
PAIR_AT = 0.40  # from an atom to its lone pair
QUALITY = {"low": (854, 480, 24), "medium": (1280, 720, 30), "high": (1920, 1080, 60),
           "4k": (3840, 2160, 60)}  # fmt: skip


@lru_cache(maxsize=1)
def _default_font() -> str:
    installed = set(manimpango.list_fonts())
    wanted = ["Inter", "Helvetica Neue", "Segoe UI", "Arial", "Liberation Sans", "DejaVu Sans"]
    return next((font for font in wanted if font in installed), "")


def _ramp(t: float, start: float, end: float) -> float:
    return smooth(min(max((t - start) / (end - start), 0.0), 1.0))


@dataclass
class _Dressing:
    """How the labels around each atom are arranged in one state."""

    h_side: dict[int, np.ndarray]
    pair_angle: dict[int, float]
    charge_angle: dict[int, float]
    label_at: dict[tuple[int, ...], np.ndarray]  # stereo label -> offset from its place


def _loose(state: State, atom: int) -> list[int]:
    """The lone pairs and unpaired electrons on an atom."""
    return [*state.pairs_on(atom), *state.singles_on(atom)]


def _roman(value: int) -> str:
    numerals = ["0", "I", "II", "III", "IV", "V", "VI", "VII", "VIII"]
    text = numerals[abs(value)] if abs(value) < len(numerals) else str(abs(value))
    return f"\u2212{text}" if value < 0 else text


def _ligand_text(ligands: str, hydrogens: int) -> tuple[str, str] | None:
    """(letters, lowered ending) to write against an atom, such as ("L", "2") or ("H", "3")."""
    if ligands:
        letters = ligands.rstrip("0123456789n")
        return (letters, ligands[len(letters) :]) if letters else (ligands, "")
    return ("H", str(hydrogens) if hydrogens > 1 else "") if hydrogens else None


class _Redraw(Animation):
    """Replaces the contents of a group on every frame."""

    def __init__(self, stage: VGroup, pieces, **options) -> None:
        self.pieces = pieces
        super().__init__(stage, rate_func=linear, **options)

    def begin(self) -> None:
        super().begin()
        # Manim now lists what to draw for the whole animation. Anything in the group at
        # this point would stay on screen behind the new frames, so leave it empty.
        self.mobject.submobjects = []

    def interpolate_mobject(self, alpha: float) -> None:
        self.mobject.submobjects = [p for group in self.pieces(alpha) for p in group]


def _around(centre: np.ndarray, start: np.ndarray, end: np.ndarray, t: float) -> np.ndarray:
    """Part-way from ``start`` to ``end``, going round ``centre`` rather than through it."""
    a, b = angle_of(start - centre), angle_of(end - centre)
    swing = (b - a + math.pi) % (2 * math.pi) - math.pi
    near, far = np.linalg.norm(start - centre), np.linalg.norm(end - centre)
    return centre + (near + (far - near) * t) * unit(a + swing * t)


def _nearest(a: np.ndarray, b: np.ndarray, start: bool, end: bool) -> float:
    """The gap between two curves, leaving out a shared ``start`` or ``end``."""
    part = slice(20 if start else 0, -20 if end else None)
    return float(np.linalg.norm(a[part][:, None] - b[part][None], axis=2).min())


class Mechanism:
    """Draws any moment of a reaction, and plays the whole thing."""

    def __init__(
        self,
        reaction,
        theme: str | Theme = "dark",
        lone_pairs: str = "reacting",
        font: str | None = None,
        speed: float = 1.0,
        carbons: str = "ends",
        show_stereo: bool = False,
        show_oxidation: bool = False,
    ) -> None:
        """
        carbons:    "lines" for organic line drawings, with carbons as bare corners and ends,
                    "ends" to write out the carbons at the ends of chains (CH3), or
                    "all" to write out every carbon.
        lone_pairs: "reacting" shows them on atoms the arrows touch, "all" on every atom,
                    "none" hides them.
        speed:      2 plays twice as fast.
        show_stereo: write (R) or (S) beside stereocentres and (E) or (Z) beside double bonds.
        show_oxidation: write the oxidation state beside transition metals, such as (II).
        """
        if lone_pairs not in ("reacting", "all", "none"):
            raise ValueError("lone_pairs must be 'reacting', 'all' or 'none'.")
        if carbons not in ("lines", "ends", "all"):
            raise ValueError("carbons must be 'lines', 'ends' or 'all'.")
        if isinstance(theme, str) and theme not in THEMES:
            raise ValueError(f"theme must be one of {', '.join(THEMES)}.")
        self.theme = THEMES[theme] if isinstance(theme, str) else theme
        self.font = _default_font() if font is None else font
        self.speed = speed
        self.title, self.result = reaction.title, reaction.result
        self.states, self.steps = reaction._solve()
        self.also = self.states[-1].also
        self.positions = reaction.positions()
        self.motions = [
            layout.Motion(state, start, end)
            for state, start, end in zip(self.states[1:], self.positions, self.positions[1:])
        ]
        story = layout.Story.of(self.states)
        self.wedges = [
            layout.wedges(state, where, story) for state, where in zip(self.states, self.positions)
        ]
        # Small labels in brackets, by the atom or bond they belong to
        self.stereo = [state.stereo() if show_stereo else {} for state in self.states]
        if show_oxidation:
            for labels, state in zip(self.stereo, self.states):
                labels |= {(m,): _roman(value) for m, value in state.oxidation().items()}
        named = {
            i: reaction.ligands.get(atom.name, "") for i, atom in enumerate(self.states[0].atoms)
        }
        # A "*" stands for a group that is not drawn, and its short name takes its place.
        self.symbols = {
            i: (named[i] or "R") if atom.symbol == "*" else atom.label
            for i, atom in enumerate(self.states[0].atoms)
        }
        self.beside = {
            i: None if atom.symbol == "*" else _ligand_text(named[i], atom.hydrogens)
            for i, atom in enumerate(self.states[0].atoms)
        }
        self.metals = {i for i, a in enumerate(self.states[0].atoms) if is_metal(a.symbol)}

        touched = {a for s in self.steps for w in s.arrows for a in (*w.source, *w.target)}
        everyone = set(range(len(self.states[0].atoms)))
        self.show_pairs = {"reacting": touched, "all": everyone, "none": set()}[lone_pairs]
        self.carbons = carbons
        self.labelled = {i for i in everyone if self._needs_label(i)}
        self.dressing = [
            self._dress(state, step, where, labels)
            for state, step, where, labels in zip(
                self.states, [*self.steps, None], self.positions, self.stereo
            )
        ]
        self._settle_pairs()
        spans = [w[:, :2].max(axis=0) - w[:, :2].min(axis=0) + 1.2 for w in self.positions]
        wide, tall = np.max(spans, axis=0)
        self.scale = min(12.0 / wide, 5.0 / tall, 1.9)
        self._letters: dict[tuple, VMobject] = {}

    def _needs_label(self, atom: int) -> bool:
        """Everything but carbon gets its symbol. For carbon it depends on the style."""
        drawn = self.states[0].atoms[atom]
        if self.carbons == "all" or drawn.symbol != "C" or drawn.isotope:
            return True
        for state in self.states:
            symbols = [state.atoms[n].symbol for n in state.neighbours(atom)]
            if symbols.count("H") == 3:
                return True
            if self.carbons == "ends" and len(symbols) - symbols.count("H") <= 1:
                return True
            # A carbon joined to no other carbon, as in CH3Br, would be hard to recognise.
            # In a ring, as in imidazole, a bare corner is clear enough.
            if self.carbons == "lines" and "C" not in symbols:
                if not any(ring_through(state, atom, n) for n in state.neighbours(atom)):
                    return True
        return False

    def _settle_pairs(self) -> None:
        """Hand out lone pair positions so that pairs move as little as possible."""
        for index, step in enumerate(self.steps):
            then, old, new = self.states[index + 1], self.dressing[index], self.dressing[index + 1]
            xy = self.positions[index][:, :2]
            came_from = {
                arrow.pair: angle_of(
                    xy[next(a for a in arrow.source if a != arrow.target[0])] - xy[arrow.target[0]]
                )
                for arrow in step.arrows
                if len(arrow.source) == 2 and len(arrow.target) == 1
            }
            later = self.steps[index + 1].arrows if index + 1 < len(self.steps) else []
            busy = {arrow.pair for arrow in later if len(arrow.source) == 1}
            for atom in set(range(len(then.atoms))) - self.metals:
                pairs = [p for p in _loose(then, atom) if p not in busy]
                was = [came_from.get(p, old.pair_angle.get(p, 0.0)) for p in pairs]
                spots = [new.pair_angle[p] for p in pairs]
                best = min(
                    permutations(spots),
                    key=lambda order: sum(gap(a, b) ** 2 for a, b in zip(was, order)),
                )
                new.pair_angle.update(zip(pairs, best))

    # Arranging hydrogens, lone pairs and charges around each atom

    def _dress(self, state: State, step: Step | None, where: np.ndarray, labels: dict) -> _Dressing:
        xy = where[:, :2]
        out = _Dressing({}, {}, {}, {})
        aims: dict[int, tuple[int, float]] = {}  # pair -> (atom, direction)
        for arrow in step.arrows if step else []:
            if len(arrow.source) == 1 and arrow.pair is not None:
                atom = arrow.source[0]
                end = xy[list(arrow.target)].mean(axis=0) - xy[atom]
                aims[arrow.pair] = (atom, angle_of(end))
        for i in range(len(state.atoms)):
            taken = [angle_of(xy[n] - xy[i]) for n in state.neighbours(i)]
            aimed = {p: a for p, (atom, a) in aims.items() if atom == i}
            if self.beside[i] and i in self.labelled:
                sides = [math.pi, 0.0, -math.pi / 2, math.pi / 2]
                busy = [*taken, *aimed.values()]
                side = max(
                    sides,
                    key=lambda s: (
                        min(min((gap(s, b) for b in busy), default=math.pi), 1.6)
                        - (0.01 if abs(math.cos(s)) > 0.5 else 0.3) * sides.index(s)
                    ),
                )
                out.h_side[i] = unit(side)
                taken.append(side)
            for pair, angle in aimed.items():
                # Sit beside a bond, not on top of it, when the arrow points along one.
                if any(gap(angle, t) < 0.5 for t in taken):
                    clear = [d for d in layout.DIRECTIONS if min(gap(d, t) for t in taken) > 1.0]
                    aim = angle
                    angle = min(clear, key=lambda d: gap(d, aim), default=most_open(taken, aim))
                out.pair_angle[pair] = angle
                taken.append(angle)
            shown = i in self.show_pairs and i not in self.metals
            for pair in _loose(state, i):
                if pair not in aimed:
                    angle = most_open(taken, prefer=math.pi / 2)
                    out.pair_angle[pair] = angle
                    if shown or (pair in state.singles and i not in self.metals):
                        taken.append(angle)
            out.charge_angle[i] = max(  # top right if there is room
                layout.DIRECTIONS,
                key=lambda c: (
                    min(min((gap(c, t) for t in taken), default=math.pi), 0.7)
                    - 0.02 * gap(c, math.pi / 4)
                ),
            )
            if state.shown_charges[i]:
                taken.append(out.charge_angle[i])
            if (i,) in labels:
                out.label_at[(i,)] = self._label_spot(xy, xy[i], taken, i in self.labelled)
        for a, b in (place for place in labels if len(place) == 2):
            along = angle_of(xy[b] - xy[a])
            side = self._crowded_side(a, b, state, where)
            out.label_at[(a, b)] = 0.36 * unit(along - side * math.pi / 2)
        return out

    def _label_spot(
        self, xy: np.ndarray, centre: np.ndarray, taken: list[float], beside_letter: bool
    ) -> np.ndarray:
        """Room for a label near an atom, clear of its bonds and of other atoms."""

        def room(spot: np.ndarray) -> float:
            others = np.linalg.norm(xy - centre - spot, axis=1)
            return float(np.sort(others)[1]) if len(others) > 1 else 1.0

        spots = [
            r * unit(d)
            for d in layout.DIRECTIONS
            for r in ((0.52,) if beside_letter else (0.40, 0.5))
        ]
        return max(
            spots,
            key=lambda s: (
                min(min((gap(angle_of(s), t) for t in taken), default=1.0), 1.0)
                + min(room(s), 0.6)
                - 0.3 * float(np.linalg.norm(s))
            ),
        )

    # Small pieces

    def _text(self, text: str, height: float, color: str, weight: str = "MEDIUM") -> VMobject:
        key = (text, round(height, 4), color, weight)
        if key not in self._letters:
            made = Text(text, font=self.font, weight=weight, font_size=72, color=color)
            capital = self._letters.setdefault(
                ("cap", weight), Text("H", font=self.font, weight=weight, font_size=72)
            )
            self._letters[key] = made.scale(height / capital.height)
        return self._letters[key].copy()

    def _at(self, point: np.ndarray) -> np.ndarray:
        return np.array([point[0] * self.scale, point[1] * self.scale - 0.1, 0.0])

    def _color(self, symbol: str) -> str:
        kind = "metal" if is_metal(symbol) else symbol
        return self.theme.atoms.get(kind, self.theme.ink)

    def _dots(self, point: np.ndarray, angle: float, opacity: float, single: bool) -> VGroup:
        """Two dots for a pair of electrons, or one larger dot for an unpaired electron."""
        if single:
            dot = Dot(self._at(point), radius=0.058 * self.scale)
            return VGroup(dot).set_fill(self.theme.single, opacity=opacity)
        side = unit(angle + math.pi / 2) * 0.075
        dots = VGroup(
            *(Dot(self._at(point + s * side), radius=0.042 * self.scale) for s in (-1, 1))
        )
        return dots.set_fill(self.theme.pair, opacity=opacity)

    def _charge(self, value: int, at: np.ndarray, opacity: float) -> VGroup:
        color, size = self.theme.ink, 0.075 * self.scale
        centre = self._at(at)
        stroke = 1.6 * self.scale
        bits = VGroup(Circle(radius=size * 1.75, color=color, stroke_width=stroke).move_to(centre))
        bits.add(Line(centre - [size, 0, 0], centre + [size, 0, 0], stroke_width=stroke * 1.3))
        if value > 0:
            bits.add(Line(centre - [0, size, 0], centre + [0, size, 0], stroke_width=stroke * 1.3))
        if abs(value) > 1:
            number = self._text(str(abs(value)), 0.2 * self.scale, color)
            bits.add(number.next_to(bits[0], direction=np.array([-1.0, 0, 0]), buff=0.05))
        return bits.set_color(color).set_opacity(opacity).set_fill(opacity=0)

    # Bonds

    def _clearance(self, atom: int, way: np.ndarray) -> float:
        """How far from an atom its bond along ``way`` has to stop."""
        if atom not in self.labelled:
            return 0.0
        if self.states[0].atoms[atom].symbol != "*" or len(self.symbols[atom]) == 1:
            return LABEL
        written = self._text(self.symbols[atom], CAP * self.scale, self.theme.ink)
        half = np.array([written.width, written.height]) / (2 * self.scale)
        return float(min(half / np.maximum(np.abs(way), 1e-6))) + 0.1

    def _bond(
        self,
        a: int,
        b: int,
        where: np.ndarray,
        order: float,
        crowd: float,
        wedge: tuple[int, float] | None = None,
    ) -> VGroup:
        """``order`` may be fractional while a bond forms or breaks.

        ``wedge`` is (atom at the wide end, how far it points at the viewer from -1 to 1).
        """
        pa, pb = where[a, :2], where[b, :2]
        length = float(np.linalg.norm(pb - pa))
        group = VGroup()
        if order <= 0.01 or length < 1e-6:
            return group
        way = (pb - pa) / length
        normal = np.array([-way[1], way[0]])
        cut_a = self._clearance(a, way)
        cut_b = self._clearance(b, way)
        if cut_a + cut_b >= length - 0.05:
            return group
        start, end = pa + way * cut_a, pb - way * cut_b
        width = 5.2 * self.scale

        def line(shift: float, opacity: float, inset: float = 0.0) -> Line:
            p, q = start + normal * shift + way * inset, end + normal * shift - way * inset
            return Line(
                self._at(p), self._at(q), stroke_width=width, color=self.theme.ink
            ).set_opacity(opacity)

        if wedge is None:
            # A hydrogen of a CH3 centre that sits off the page.
            off_page = b if abs(where[b, 2]) > abs(where[a, 2]) else a
            wedge = off_page, where[off_page, 2]
        broad, depth = wedge
        if abs(depth) > 0.1 and 0.99 < order < 1.01:
            tip, wide = (start, end) if broad == b else (end, start)
            near = depth > 0
            half = 0.10 * min(abs(depth), 1.0) + 0.02
            if near:
                corners = [tip, wide + normal * half, wide - normal * half]
                group.add(
                    Polygon(*(self._at(p) for p in corners), stroke_width=0)
                    .set_fill(self.theme.ink, opacity=1)
                )  # fmt: skip
            else:
                for i in range(1, 7):
                    f = i / 6
                    mid = tip + (wide - tip) * f
                    group.add(
                        Line(
                            self._at(mid - normal * half * f),
                            self._at(mid + normal * half * f),
                            stroke_width=width * 0.7,
                            color=self.theme.ink,
                        )
                    )
            return group

        if order < 0.99:
            # Dashes stand for a bond that is only partly there.
            pieces = max(int(np.linalg.norm(end - start) / 0.16), 2)
            for i in range(pieces):
                p = start + (end - start) * (i + 0.2) / pieces
                q = start + (end - start) * (i + 0.8) / pieces
                group.add(
                    Line(self._at(p), self._at(q), stroke_width=width, color=self.theme.ink)
                    .set_opacity(min(1.0, order * 1.6))
                )  # fmt: skip
            return group
        group.add(line(0, 1))
        inset = 0.0 if (a in self.labelled or b in self.labelled) else 0.12
        if order > 1.01:
            group.add(line(0.15 * crowd, min(order - 1, 1), inset))
        if order > 2.01:
            group.add(line(-0.15 * crowd, min(order - 2, 1), inset))
        return group

    def _crowded_side(self, a: int, b: int, state: State, where: np.ndarray) -> float:
        """Which side of a double bond its second line goes: the side with more atoms."""
        way = where[b, :2] - where[a, :2]
        normal = np.array([-way[1], way[0]])
        total = 0.0
        for end, other in ((a, b), (b, a)):
            for n in state.neighbours(end):
                if n != other:
                    total += np.sign(round(float(np.dot(where[n, :2] - where[end, :2], normal)), 3))
        if total == 0:
            # Inside its own molecule's curve or, for a bare C=C, away from the other molecules.
            middle = where[[a, b], :2].mean(axis=0)
            own = next(f for f in state.fragments() if a in f)
            lean = float(np.dot(where[own, :2].mean(axis=0) - middle, normal))
            if abs(lean) < 0.1:
                lean = -float(np.dot(where[:, :2].mean(axis=0) - middle, normal))
            total = lean if abs(lean) > 0.1 else 0.0
        return 1.0 if total >= 0 else -1.0

    # A whole moment

    def moment(self, index: int, t: float = 0.0) -> VGroup:
        """The molecules ``t`` of the way (0 to 1) from state ``index`` to the next one."""
        last = len(self.states) - 1
        if index >= last:
            index, t = last, 0.0
        now, then = self.states[index], self.states[min(index + 1, last)]
        old, new = self.dressing[index], self.dressing[min(index + 1, last)]
        start, finish = self.positions[index], self.positions[min(index + 1, last)]
        where = np.array(start)
        if t:
            where = self.motions[index].at(smooth(t))
        flow = _ramp(t, 0.10, 0.75)  # how far the electrons have moved

        group = VGroup()
        for key in sorted({*now.bonds, *then.bonds} if t else now.bonds):
            before, after = now.bonds.get(key, 0), then.bonds.get(key, 0)
            order = before + (after - before) * flow if t else before
            wedge = self._wedge(key, index, t)
            richer, at = (now, start) if before >= after else (then, finish)
            crowd = self._crowded_side(*key, richer, at)
            group.add(self._bond(*key, where, order, crowd, wedge))

        for i, atom in enumerate(now.atoms):
            if i not in self.labelled:
                continue
            color = self._color(atom.symbol)
            letter = self._text(self.symbols[i], CAP * self.scale, color)
            group.add(letter.move_to(self._at(where[i])))
            if self.beside[i]:
                a, b = old.h_side[i], new.h_side[i]
                if not t or np.allclose(a, b):
                    sides = [(a, 1.0)]
                else:  # fade across, since sliding would run over the letter
                    sides = [(a, 1 - _ramp(t, 0.3, 0.5)), (b, _ramp(t, 0.5, 0.7))]
                for side, opacity in sides:
                    if opacity > 0.01:
                        made = self._attached(letter, self.beside[i], side, color)
                        group.add(made.set_opacity(opacity))

        self._add_pairs(group, now, then, old, new, where, t, flow, index)
        charges_now, charges_then = now.shown_charges, then.shown_charges

        for i in range(len(now.atoms)):
            q0, q1 = charges_now[i], charges_then[i]
            if not t or q0 == q1:
                shown = [(q0, 1.0)]
            else:
                shown = [(q0, 1 - _ramp(t, 0.2, 0.5)), (q1, _ramp(t, 0.5, 0.85))]
            a0, a1 = old.charge_angle[i], new.charge_angle[i]
            swing = (a1 - a0 + math.pi) % (2 * math.pi) - math.pi
            angle = a0 + swing * smooth(t)
            reach = (0.46 if i in self.labelled else 0.32) + 0.06 * (len(now.atoms[i].symbol) - 1)
            for value, opacity in shown:
                if value and opacity > 0.01:
                    group.add(self._charge(value, where[i, :2] + reach * unit(angle), opacity))
        self._add_labels(group, index, where, t)
        return group

    def _wedge(self, key: tuple[int, int], index: int, t: float) -> tuple[int, float] | None:
        old, new = self.wedges[index], self.wedges[min(index + 1, len(self.wedges) - 1)]
        for ends in (key, key[::-1]):
            if ends in old or (t and ends in new):
                start = old.get(ends, 0)
                return ends[1], start + (new.get(ends, 0) - start) * smooth(t) if t else start
        return None

    def _add_labels(self, group: VGroup, index: int, where: np.ndarray, t: float) -> None:
        after = min(index + 1, len(self.states) - 1)
        old, new = self.stereo[index], self.stereo[after] if t else self.stereo[index]
        for place in {**old, **new}:
            a = self.dressing[index].label_at.get(place)
            b = self.dressing[after].label_at.get(place) if t else a
            if old.get(place) == new.get(place):
                shown = [(old[place], 1.0)]
                spot = a * (1 - smooth(t)) + b * smooth(t)
                if np.linalg.norm(spot) < 0.3:  # swing around the atom, not across it
                    spot = 0.4 * unit(angle_of(spot) if np.linalg.norm(spot) > 0.02 else 1.5)
                spots = [spot]
            else:
                shown, spots = [], []
                if place in old:
                    shown.append((old[place], 1 - _ramp(t, 0.15, 0.4)))
                    spots.append(a)
                if place in new:
                    shown.append((new[place], _ramp(t, 0.7, 0.95)))
                    spots.append(b)
            middle = where[list(place), :2].mean(axis=0)
            for (label, opacity), spot in zip(shown, spots):
                if opacity > 0.01:
                    made = self._text(f"({label})", 0.22 * self.scale, self.theme.stereo)
                    group.add(made.move_to(self._at(middle + spot)).set_opacity(opacity))

    def _attached(
        self, letter: VMobject, text: tuple[str, str], side: np.ndarray, color: str
    ) -> VGroup:
        """What is written against an atom: its hydrogens (H3) or its ligands (L2)."""
        h = self._text(text[0], CAP * self.scale, color)
        bits = VGroup(h)
        if text[1]:
            digit = self._text(text[1], CAP * 0.62 * self.scale, color)
            digit.move_to(h.get_corner(DOWN + np.array([1.0, 0, 0])))
            bits.add(digit.shift([digit.width / 2 + 0.03 * self.scale, 0, 0]))
        x = (letter.width + bits.width) / 2 + 0.05 * self.scale
        y = CAP * self.scale * 1.35
        # Line up the H itself, not the H with its lower number.
        offset = bits.get_center() - h.get_center()
        return bits.move_to(letter.get_center() + [side[0] * x, side[1] * y, 0] + [0, offset[1], 0])

    def _pair_point(
        self, atom: int, state: State, angle: float, where: np.ndarray, single: bool = False
    ) -> np.ndarray:
        wide = 0.10 * (len(state.atoms[atom].symbol) - 1) * abs(math.cos(angle))
        # A radical dot sits close to a bare corner, where there is no letter to clear.
        reach = 0.22 if single and atom not in self.labelled else PAIR_AT
        return where[atom, :2] + (reach + wide) * unit(angle)

    def _add_pairs(self, group, now, then, old, new, where, t, flow, index) -> None:
        bond_of = {}  # pair -> the bond it joins or comes from
        if t:
            for arrow in self.steps[index].arrows:
                if len(arrow.source) == 1:
                    bond_of[arrow.pair] = arrow.new_bond()
                elif len(arrow.target) == 1:
                    bond_of[arrow.pair] = arrow.source
                elif 0.02 < flow < 0.98:
                    # Bond to bond: the electrons are only seen on the way across.
                    a = where[list(arrow.source), :2].mean(axis=0)
                    b = where[list(arrow.target), :2].mean(axis=0)
                    glow = min(1.0, 4 * flow, 4 * (1 - flow))
                    spot, way = a + (b - a) * flow, angle_of(b - a)
                    group.add(self._dots(spot, way, glow, arrow.single))
        old_owner = {**now.lone_pairs, **now.singles}
        new_owner = {**then.lone_pairs, **then.singles} if t else old_owner
        for pair in {**old_owner, **new_owner}:
            here, there = old_owner.get(pair), new_owner.get(pair)
            atom = here if here is not None else there
            single = pair in now.singles or pair in then.singles
            if atom in self.metals:
                self._add_metal_pair(group, pair, atom, bond_of, now, old, new, where, t, index)
                continue
            if atom not in self.show_pairs and not single:
                continue
            if here is not None and there is not None:
                a0 = old.pair_angle[pair]
                a1 = new.pair_angle[pair] if t else a0
                swing = (a1 - a0 + math.pi) % (2 * math.pi) - math.pi
                angle = a0 + swing * smooth(t)
                spot = self._pair_point(atom, now, angle, where, single)
                group.add(self._dots(spot, angle, 1, single))
                continue
            middle = where[list(bond_of[pair]), :2].mean(axis=0)
            if here is not None:  # lone pair becoming a bond
                angle = old.pair_angle[pair]
                home = self._pair_point(atom, now, angle, where, single)
                point = _around(where[atom, :2], home, middle, flow)
                opacity = 1 - _ramp(t, 0.5, 0.75)
            else:  # bond becoming a lone pair
                angle = new.pair_angle[pair]
                home = self._pair_point(atom, now, angle, where, single)
                point = _around(where[atom, :2], middle, home, flow)
                opacity = _ramp(t, 0.1, 0.3)
            if opacity > 0.01:
                group.add(self._dots(point, angle, opacity, single))

    def _add_metal_pair(self, group, pair, atom, bond_of, now, old, new, where, t, index) -> None:
        """A metal has many electrons of its own, so only the ones that move are drawn."""

        def starts(step: int) -> bool:
            arrows = self.steps[step].arrows if step < len(self.steps) else []
            return any(a.pair == pair and len(a.source) == 1 for a in arrows)

        flow = _ramp(t, 0.10, 0.75)
        look = new if t and not starts(index) else old
        home = self._pair_point(atom, now, look.pair_angle.get(pair, 0.0), where)
        point, opacity = home, 0.0
        if starts(index):
            middle = where[list(bond_of[pair]), :2].mean(axis=0) if t else home
            point = _around(where[atom, :2], home, middle, flow) if t else home
            opacity = 1 - _ramp(t, 0.5, 0.75)
        elif pair in bond_of:
            middle = where[list(bond_of[pair]), :2].mean(axis=0)
            point = _around(where[atom, :2], middle, home, flow)
            opacity = _ramp(t, 0.1, 0.3) * (1 if starts(index + 1) else 1 - _ramp(t, 0.8, 1.0))
        elif t and starts(index + 1):
            opacity = _ramp(t, 0.7, 1.0)
        if opacity > 0.01:
            single = pair in now.singles or pair in self.states[index + bool(t)].singles
            angle = angle_of(point - where[atom, :2])
            group.add(self._dots(point, angle, opacity, single))

    # Curved arrows

    def _arrow_paths(self, index: int) -> list[np.ndarray]:
        state, where = self.states[index], self.positions[index]
        xy, look = where[:, :2], self.dressing[index]
        blocks = [(xy[i], {i}) for i in range(len(state.atoms))]
        blocks += [(xy[i] + side * [0.36, 0.45], {i}) for i, side in look.h_side.items()]
        blocks += [
            (self._pair_point(atom, state, look.pair_angle[p], where), {("pair", p)})
            for p, atom in state.lone_pairs.items()
            if atom in self.show_pairs and atom not in self.metals
        ]
        blocks += [
            (self._pair_point(atom, state, look.pair_angle[e], where, True), {("pair", e)})
            for e, atom in state.singles.items()
            if atom not in self.metals
        ]
        blocks += [
            (xy[i] + 0.5 * unit(look.charge_angle[i]), {("charge", i)})
            for i, q in enumerate(state.shown_charges)
            if q
        ]
        blocks += [
            (xy[list(place)].mean(axis=0) + spot, {("label", *place)})
            for place, spot in look.label_at.items()
        ]
        for a, b in state.bonds:
            # Points along each bond, leaving out the end an arrow may need to reach.
            for f in (0.4, 0.55, 0.7):
                blocks.append((xy[a] + f * (xy[b] - xy[a]), {("bond", a, b)}))
                blocks.append((xy[b] + f * (xy[a] - xy[b]), {("bond", a, b)}))
        bond_marks = {("bond", a, b) for a, b in state.bonds}
        paths: list[np.ndarray] = []
        drawn: list[Arrow] = []
        for arrow in self.steps[index].arrows:
            options = []
            for side in {"left": [1], "right": [-1], None: [1, -1]}[arrow.bend]:
                for bulge in (0.25, 0.35, 0.45, 0.6, 0.8, 1.0):
                    path = self._curve(arrow, state, where, look, side, bulge)
                    own = {("pair", arrow.pair), *arrow.target}
                    own |= {
                        ("bond", *bond_key(*ends))
                        for ends in (arrow.source, arrow.target)
                        if len(ends) == 2
                    }
                    if len(arrow.source) == 1:
                        own |= set(arrow.source)
                    if len(arrow.source) == len(arrow.target) == 2:
                        # Go around the atom two bonds share, not across it.
                        own -= set(arrow.source) & set(arrow.target)
                    crowding = 0.0
                    for spot, who in blocks:
                        if not who & own:
                            # Crossing a bond is untidy; crossing a letter is unreadable.
                            room = 0.25 if who <= bond_marks else 0.42
                            near = float(np.linalg.norm(path - spot, axis=1).min())
                            crowding += max(room - near, 0.0) ** 2
                    for other, earlier in zip(paths, drawn):
                        # Fishhooks may start together and are meant to meet, so for them only
                        # the way between counts.
                        near = _nearest(
                            path,
                            other,
                            start=arrow.single and arrow.source == earlier.source,
                            end=arrow.single and set(arrow.target) == set(earlier.target),
                        )
                        crowding += max(0.42 - near, 0.0) ** 2
                    if len(arrow.source) == 2 and state.bonds[bond_key(*arrow.source)] == 2:
                        # Leave from the clear side of a double bond.
                        a, b = bond_key(*arrow.source)
                        along = xy[b] - xy[a]
                        second = self._crowded_side(a, b, state, where) * np.array(
                            [-along[1], along[0]]
                        )
                        if np.dot(path[0] - (xy[a] + xy[b]) / 2, second) > 0.02:
                            crowding += 0.1
                    higher = 0.05 if path[:, 1].mean() > path[[0, -1], 1].mean() else 0.0
                    options.append((higher - 0.15 * bulge - 4 * crowding, len(options), path))
            paths.append(max(options, key=lambda o: (o[0], -o[1]))[2])
            drawn.append(arrow)
        return paths

    def _curve(self, arrow: Arrow, state, where, look, side: int, bulge: float) -> np.ndarray:
        xy = where[:, :2]
        if len(arrow.source) == 1:
            atom = arrow.source[0]
            if atom in self.show_pairs or arrow.single:
                angle = look.pair_angle[arrow.pair]
                start = self._pair_point(atom, state, angle, where, arrow.single)
                start = start + 0.06 * unit(angle)
            else:
                start = xy[atom]
            from_bond = False
        else:
            start, from_bond = xy[list(arrow.source)].mean(axis=0), True
        end = xy[list(arrow.target)].mean(axis=0)
        onto_atom = arrow.target[0] if len(arrow.target) == 1 else None
        forming = len(arrow.target) == 2 and bond_key(*arrow.target) not in state.bonds
        if arrow.single and arrow.new_bond() and (onto_atom is not None or forming):
            # Two fishhooks meet halfway along the bond they make.
            donor, acceptor = arrow.new_bond()
            onto_atom = None
            end = 0.54 * xy[donor] + 0.46 * xy[acceptor]
        elif forming:
            # The bond is not there yet, so point at the atom it will reach.
            onto_atom = arrow.new_bond()[1]
            end = xy[onto_atom]
        elif not from_bond and len(arrow.target) == 2:
            # Point past the middle of the bond, clear of the atom the pair sits on.
            other = next(a for a in arrow.target if a != atom)
            end = 0.4 * xy[atom] + 0.6 * xy[other]
        way = end - start
        length = max(float(np.linalg.norm(way)), 1e-6)
        way = way / length
        normal = side * np.array([-way[1], way[0]])
        if from_bond:
            start = start + 0.10 * normal + (0.06 * way if arrow.single else 0.0)
        elif atom in self.show_pairs:
            start = start + 0.10 * normal
        height = bulge * max(length, 0.75)
        lift = start + 0.15 * length * way + height * normal
        slant = 0.35 if from_bond and len(arrow.target) == 1 else 0.10
        fall = end - slant * length * way + height * normal
        if onto_atom is not None:
            wide = 0.03 * (len(state.atoms[onto_atom].symbol) - 1)
            reach = 0.32 + wide if onto_atom in self.labelled else 0.12
        elif arrow.single and (forming or len(arrow.target) == 1):
            reach = 0.05
        else:
            made = state.bonds.get(bond_key(*arrow.target), 0)
            reach = 0.14 if made < 2 else 0.24
        end = end + reach * (fall - end) / np.linalg.norm(fall - end)
        s = np.linspace(0, 1, 60)[:, None]
        return (
            (1 - s) ** 3 * start
            + 3 * (1 - s) ** 2 * s * lift
            + 3 * (1 - s) * s**2 * fall
            + s**3 * end
        )

    def arrows(self, index: int, progress: list[float], opacity: float = 1.0) -> VGroup:
        """The curved arrows of a step, each drawn as far as its ``progress`` (0 to 1)."""
        group = VGroup()
        if opacity <= 0.01:
            return group
        for arrow, path, done in zip(self.steps[index].arrows, self._paths(index), progress):
            count = 2 + round(done * (len(path) - 2))
            if done <= 0.02 or count < 4:
                continue
            path = path[:count]
            size = 0.17
            tip = path[-1]
            away = np.linalg.norm(path - tip, axis=1)
            cut = next((i for i in range(len(path) - 1, 0, -1) if away[i] >= size), 1)
            back = path[cut]
            way = (tip - back) / max(float(np.linalg.norm(tip - back)), 1e-6)
            normal = np.array([-way[1], way[0]])
            base = back - way * 0.02
            corners = [tip, base + normal * 0.085, base - normal * 0.085]
            if arrow.single:  # half a head, on the outside of the curve
                chord = path[-1] - path[0]
                lean = path[len(path) // 2] - path[0]
                outside = 1.0 if chord[0] * lean[1] - chord[1] * lean[0] > 0 else -1.0
                corners = [tip, base + outside * normal * 0.115, base]
            line = VMobject(color=self.theme.arrow, stroke_width=5.0 * self.scale)
            line.set_points_as_corners([self._at(p) for p in path[: cut + 1]])
            head = Polygon(
                *(self._at(p) for p in corners),
                stroke_width=0,
            ).set_fill(self.theme.arrow, opacity=opacity)
            group.add(line.set_stroke(opacity=opacity), head)
        return group

    def _paths(self, index: int) -> list[np.ndarray]:
        if not hasattr(self, "_path_cache"):
            self._path_cache = {}
        if index not in self._path_cache:
            self._path_cache[index] = self._arrow_paths(index)
        return self._path_cache[index]

    # Words

    def caption(self, text: str) -> VMobject:
        made = self._text(text, 0.21, self.theme.quiet, "NORMAL")
        if made.width > 12.5:
            made.scale(12.5 / made.width)
        return made.to_edge(DOWN, buff=0.7)

    def heading(self, text: str) -> VMobject:
        made = self._text(text, 0.34, self.theme.ink, "SEMIBOLD")
        if made.width > 12.5:
            made.scale(12.5 / made.width)
        return made.to_edge(UP, buff=0.65)

    def note(self, text: str) -> VMobject:
        made = self._text(text, 0.18, self.theme.quiet, "NORMAL")
        return made.to_edge(UP, buff=1.22 if self.title else 0.65)

    # Playing

    def play(self, scene: Scene) -> None:
        pace = 1 / self.speed
        stage = VGroup(*self.moment(0))
        words: VMobject | None = None

        def say(text: str | None) -> list:
            nonlocal words
            changes = [FadeOut(words)] if words else []
            words = self.caption(text) if text else None
            return changes + ([FadeIn(words)] if words else [])

        opening = [FadeIn(stage)]
        if self.title:
            opening.append(FadeIn(self.heading(self.title), shift=0.15 * DOWN))
        scene.play(*opening, run_time=0.8 * pace)
        scene.wait(0.4 * pace)

        for index, step in enumerate(self.steps):
            count = len(step.arrows)
            words_change = say(step.caption)
            if words_change:
                scene.play(*words_change, run_time=0.5 * pace)

            def draw(alpha: float, index=index, count=count) -> tuple[VGroup, ...]:
                # Arrows start one after another, overlapping a little.
                share = 1 / (1 + 0.75 * (count - 1))
                progress = [
                    _ramp(alpha, 0.75 * share * i, 0.75 * share * i + share) for i in range(count)
                ]
                return self.moment(index), self.arrows(index, progress)

            def react(alpha: float, index=index, count=count) -> tuple[VGroup, ...]:
                fade = 1 - _ramp(alpha, 0.0, 0.18)
                return self.moment(index, alpha), self.arrows(index, [1.0] * count, fade)

            scene.play(_Redraw(stage, draw, run_time=(0.5 + 0.7 * count) * pace))
            scene.wait(0.7 * pace)
            scene.play(_Redraw(stage, react, run_time=2.6 * pace))
            stage.submobjects = list(self.moment(index + 1))
            scene.wait(0.6 * pace)

        changes = say(self.result)
        if self.also:
            twin = "Its mirror image" if self.also == "mirror image" else "Another isomer"
            changes.append(FadeIn(self.note(f"{twin} can form too")))
        if changes:
            scene.play(*changes, run_time=0.5 * pace)
        scene.wait(1.8 * pace)


def render(reaction, path: Path, quality: str = "high", theme: str = "dark", **style) -> Path:
    """Render a reaction to a video file."""
    if quality not in QUALITY:
        raise ValueError(f"quality must be one of {', '.join(QUALITY)}.")
    if path.suffix.lower() not in (".mp4", ".gif"):
        raise ValueError("Save the animation as .mp4 or .gif.")
    drawing = Mechanism(reaction, theme=theme, **style)
    width, height, rate = QUALITY[quality]
    return _run(drawing, path, lambda scene: drawing.play(scene), width, height, rate)


def still(reaction, path: Path, step: int = 1, theme: str = "dark", **style) -> Path:
    """Render one step, with all its arrows, to a .png."""
    if path.suffix.lower() != ".png":
        raise ValueError("Save the image as .png.")
    drawing = Mechanism(reaction, theme=theme, **style)
    if not 1 <= step <= len(drawing.steps):
        raise ValueError(f"step must be between 1 and {len(drawing.steps)}.")

    def pose(scene: Scene) -> None:
        index = step - 1
        scene.add(drawing.moment(index))
        scene.add(drawing.arrows(index, [1.0] * len(drawing.steps[index].arrows)))
        if drawing.title:
            scene.add(drawing.heading(drawing.title))
        if drawing.steps[index].caption:
            scene.add(drawing.caption(drawing.steps[index].caption))

    return _run(drawing, path, pose, 1920, 1080, 30)


def _run(drawing: Mechanism, path: Path, construct, width: int, height: int, rate: int) -> Path:
    class Film(Scene):
        def construct(self) -> None:
            construct(self)

    kind = path.suffix.lower()
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as folder:
        settings = {
            "media_dir": folder,
            "pixel_width": width,
            "pixel_height": height,
            "frame_width": 8 * width / height,
            "frame_height": 8.0,
            "frame_rate": rate,
            "background_color": drawing.theme.background,
            "verbosity": "ERROR",
            "progress_bar": "none",
            "disable_caching": True,
            "format": kind[1:],
            "write_to_movie": kind != ".png",
            "save_last_frame": kind == ".png",
        }
        with tempconfig(settings):
            film = Film()
            film.render()
            writer = film.renderer.file_writer
            made = {
                ".png": lambda: writer.image_file_path,
                ".gif": lambda: writer.gif_file_path,
                ".mp4": lambda: writer.movie_file_path,
            }[kind]()
        shutil.copyfile(made, path)
    return path
