"""The part people use: describe a reaction, then play or save it."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from . import layout
from .model import (
    Arrow,
    ChemistryError,
    State,
    Step,
    apply_step,
    parse,
    read_place,
    written_order,
)


class Reaction:
    """A reaction mechanism, written as reactants and curved arrows.

    >>> rxn = Reaction("[OH-]", "CBr")
    >>> rxn.arrow(from_="O lone pair", to="C")
    >>> rxn.arrow(from_="C-Br bond", to="Br")
    >>> rxn.animate("sn2.mp4")                              # doctest: +SKIP
    """

    def __init__(
        self,
        *reactants: str,
        title: str | None = None,
        show_h: list[str] | str | None = None,
        result: str | None = None,
        ligands: dict[str, str] | None = None,
    ) -> None:
        """
        reactants: SMILES text, one per molecule.
        title:     text shown at the top.
        show_h:    carbons (or other atoms) whose hydrogens are drawn out, such as "C1".
        result:    caption for the end of the animation.
        ligands:   short names to write beside a metal, such as {"Pd1": "L2"}. They only watch.
                   A "*" in the SMILES is drawn as its name here, such as {"*1": "CoA"}, or as R.
        """
        self.reactants = list(reactants)
        self.title = title
        self.show_h = [show_h] if isinstance(show_h, str) else list(show_h or [])
        self.result = result
        self._start = parse(self.reactants, self.show_h)
        self._steps = [Step()]
        self.ligands = dict(ligands or {})
        for name in self.ligands:
            if len(read_place(self._start, name)) != 1:
                raise ChemistryError(f"Ligands belong to one atom, not {name!r}.")

    # Describing the reaction

    @property
    def atoms(self) -> list[str]:
        """Names to use in arrows. Atoms are numbered per element, in SMILES order."""
        return [atom.name for atom in self._start.atoms]

    @property
    def bonds(self) -> list[str]:
        """The starting bonds, such as ["C1-C2", "C2=O1"]."""
        marks = {1: "-", 2: "=", 3: "#"}
        return [
            f"{self.atoms[a]}{marks[order]}{self.atoms[b]}"
            for (a, b), order in self._start.bonds.items()
        ]

    def arrow(self, from_: str, to: str, bend: str | None = None) -> Reaction:
        """Move two electrons.

        from_: a lone pair ("O1 lone pair") or a bond ("C1-Br1 bond").
        to:    an atom ("C1") or a bond ("C1-C2").
        bend:  "left" or "right" of the direction of travel. Chosen for you if left out.
        """
        return self._add_arrow(from_, to, bend, single=False)

    def fishhook(self, from_: str, to: str, bend: str | None = None) -> Reaction:
        """Move one electron, as radicals do.

        A new bond needs two fishhooks that meet, and so does a bond that breaks evenly.

        from_: an unpaired electron ("Br1 radical") or a bond ("Br1-Br2 bond").
        to:    an atom of that bond ("Br1"), or the bond that forms ("C1-Br1").
        bend:  "left" or "right" of the direction of travel. Chosen for you if left out.
        """
        return self._add_arrow(from_, to, bend, single=True)

    def _add_arrow(self, from_: str, to: str, bend: str | None, single: bool) -> Reaction:
        if bend not in (None, "left", "right"):
            raise ValueError("bend must be 'left', 'right' or None.")
        source, target = read_place(self._start, from_), read_place(self._start, to)
        order = written_order(from_)
        self._steps[-1].arrows.append(Arrow(source, target, bend, order, single=single))
        return self

    def step(self, caption: str | None = None) -> Reaction:
        """Start the next step. Arrows in the same step happen at the same time."""
        if self._steps[-1].arrows:
            self._steps.append(Step(caption=caption))
        else:
            self._steps[-1].caption = caption
        return self

    def set_stereo(self, place: str, label: str) -> Reaction:
        """Choose the arrangement this step gives where the arrows leave it open.

        place: a carbon ("C2") with "R" or "S", or a double bond ("C1=C2") with "E" or "Z".
        """
        where = read_place(self._start, place)
        if label not in (("R", "S", "r", "s") if len(where) == 1 else ("E", "Z")):
            raise ValueError("Use R or S for an atom, and E or Z for a double bond.")
        self._steps[-1].stereo[tuple(sorted(where))] = label
        return self

    def endo(self, group: str | None = None) -> Reaction:
        """In this step's cycloaddition, tuck ``group`` under the diene.

        group: an atom attached to the double bond that reacts, such as "C7". Left out, it is
               the group that the endo rule picks. This is also what happens if you say nothing.
        """
        return self._approach("endo", group)

    def exo(self, group: str | None = None) -> Reaction:
        """In this step's cycloaddition, point ``group`` away from the diene."""
        return self._approach("exo", group)

    def _approach(self, way: str, group: str | None) -> Reaction:
        place = read_place(self._start, group) if group else (None,)
        if len(place) != 1:
            raise ValueError(f"Name one atom of the group, not {group!r}.")
        self._steps[-1].approach = (way, place[0])
        return self

    # Looking at the outcome

    def _solve(self) -> tuple[list[State], list[Step]]:
        states, steps = [self._start], []
        for number, step in enumerate((s for s in self._steps if s.arrows), start=1):
            try:
                after, done = apply_step(states[-1], step)
            except ChemistryError as error:
                raise ChemistryError(f"Step {number}: {error}") from None
            states.append(after)
            steps.append(done)
        return states, steps

    @property
    def states(self) -> list[State]:
        """The atoms, bonds and charges before the first step and after each one."""
        return self._solve()[0]

    @property
    def products(self) -> list[str]:
        """SMILES of everything present at the end."""
        return sorted(self.states[-1].smiles().split("."))

    @property
    def stereo(self) -> list[dict[str, str]]:
        """R, S, E and Z labels before the first step and after each one."""
        return [
            {"=".join(self.atoms[a] for a in place): label for place, label in s.stereo().items()}
            for s in self.states
        ]

    @property
    def racemic(self) -> bool:
        """Whether the mirror image of the drawn product forms just as easily.

        Only ring-forming additions are followed. ``stereo`` and ``products`` describe the one
        that is drawn.
        """
        return self.states[-1].also == "mirror image"

    @property
    def oxidation_states(self) -> list[dict[str, int]]:
        """The oxidation state of each transition metal, before the first step and after each."""
        return [
            {self.atoms[metal]: value for metal, value in state.oxidation().items()}
            for state in self.states
        ]

    def positions(self) -> list[layout.Positions]:
        """Atom positions for each state, in bond lengths."""
        states, steps = self._solve()
        story = layout.Story.of(states)
        found: list[layout.Positions] = []
        for i, (state, step) in enumerate(zip(states, [*steps, None])):
            before = found[-1] if found else None
            found.append(layout.place(state, step, before, story, steps[i + 1 :]))
        return found

    # Showing it

    def play(self, scene: Any, **style: Any) -> None:
        """Play the mechanism inside a Manim scene of your own."""
        from .drawing import Mechanism

        Mechanism(self, **style).play(scene)

    def animate(
        self,
        path: str | Path = "reaction.mp4",
        quality: str = "high",
        theme: str = "dark",
        **style: Any,
    ) -> Path:
        """Save a video (.mp4 or .gif). quality is "low", "medium", "high" or "4k"."""
        from .drawing import render

        return render(self, Path(path), quality=quality, theme=theme, **style)

    def image(
        self, path: str | Path = "reaction.png", step: int = 1, theme: str = "dark", **style: Any
    ) -> Path:
        """Save a still of one step with its arrows drawn."""
        from .drawing import still

        return still(self, Path(path), step=step, theme=theme, **style)

    # Plain data, so that other programs can play the same reaction

    def to_dict(self) -> dict[str, Any]:
        """Everything needed to redraw the reaction, as plain JSON-ready data."""
        states, steps = self._solve()
        story = layout.Story.of(states)

        def name(place: tuple[int, ...]) -> str:
            return "-".join(self.atoms[a] for a in place)

        def source(arrow: Arrow) -> str:
            text = name(arrow.source)
            return text.replace("-", {2: "=", 3: "#"}[arrow.order]) if arrow.order else text

        return {
            "format": "visualchem/1",
            "reactants": self.reactants,
            "title": self.title,
            "show_h": self.show_h,
            "result": self.result,
            "ligands": self.ligands,
            "steps": [
                {
                    "caption": step.caption,
                    "arrows": [
                        {
                            "from": source(a),
                            "to": name(a.target),
                            "bend": a.bend,
                            "electrons": 1 if a.single else 2,
                        }
                        for a in step.arrows
                    ],
                    "stereo": {name(place): label for place, label in step.stereo.items()},
                    "approach": step.approach
                    and {
                        "way": step.approach[0],
                        "group": None if step.approach[1] is None else name(step.approach[1:]),
                    },
                }
                for step in steps
            ],
            "frames": [
                {
                    "also": state.also,
                    "atoms": [
                        {
                            "name": atom.name,
                            "symbol": atom.symbol,
                            "isotope": atom.isotope,
                            "hydrogens": atom.hydrogens,
                            "charge": state.shown_charges[i],
                            "oxidation": state.oxidation().get(i),
                            "lone_pairs": len(state.pairs_on(i)),
                            "unpaired": len(state.singles_on(i)),
                            "stereo": state.stereo().get((i,)),
                            "position": [round(float(v), 3) + 0.0 for v in where[i]],
                        }
                        for i, atom in enumerate(state.atoms)
                    ],
                    "bonds": [
                        {
                            "atoms": name(key),
                            "order": order,
                            "stereo": state.stereo().get(key),
                        }
                        for key, order in state.bonds.items()
                    ],
                    # +1 is a wedge towards the viewer and -1 a dash away, widening from -> to.
                    "wedges": [
                        {"from": self.atoms[a], "to": self.atoms[b], "towards": way}
                        for (a, b), way in layout.wedges(state, where, story).items()
                    ],
                }
                for state, where in zip(states, self.positions())
            ],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Reaction:
        """Rebuild a reaction saved with to_dict."""
        if data.get("format") != "visualchem/1":
            raise ValueError("This is not a visualchem reaction.")
        rxn = cls(
            *data["reactants"],
            title=data.get("title"),
            show_h=data.get("show_h"),
            result=data.get("result"),
            ligands=data.get("ligands"),
        )
        for step in data["steps"]:
            rxn.step(step.get("caption"))
            for arrow in step["arrows"]:
                single = arrow.get("electrons") == 1
                rxn._add_arrow(arrow["from"], arrow["to"], arrow.get("bend"), single)
            for place, label in step.get("stereo", {}).items():
                rxn.set_stereo(place, label)
            if approach := step.get("approach"):
                rxn._approach(approach["way"], approach["group"])
        return rxn
