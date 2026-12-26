"""The part people use: describe a reaction, then play or save it."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

from rdkit import Chem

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
    ) -> None:
        """
        reactants: SMILES text, one per molecule.
        title:     text shown at the top.
        show_h:    carbons (or other atoms) whose hydrogens are drawn out, such as "C1".
        result:    caption for the end of the animation.
        """
        self.reactants = list(reactants)
        self.title = title
        self.show_h = [show_h] if isinstance(show_h, str) else list(show_h or [])
        self.result = result
        self._start = parse(self.reactants, self.show_h)
        self._steps = [Step()]
        for text in self.reactants:
            mol = Chem.MolFromSmiles(text)
            if any(
                e.specified == Chem.StereoSpecified.Specified
                for e in Chem.FindPotentialStereo(mol)
            ):
                warnings.warn(
                    f"{text}: stereochemistry is not drawn yet, so it will be left out.",
                    stacklevel=2,
                )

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
        if bend not in (None, "left", "right"):
            raise ValueError("bend must be 'left', 'right' or None.")
        source, target = read_place(self._start, from_), read_place(self._start, to)
        self._steps[-1].arrows.append(Arrow(source, target, bend, written_order(from_)))
        return self

    def step(self, caption: str | None = None) -> Reaction:
        """Start the next step. Arrows in the same step happen at the same time."""
        if self._steps[-1].arrows:
            self._steps.append(Step(caption=caption))
        else:
            self._steps[-1].caption = caption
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

    def positions(self) -> list[layout.Positions]:
        """Atom positions for each state, in bond lengths."""
        states, steps = self._solve()
        found: list[layout.Positions] = []
        for state, step in zip(states, [*steps, None]):
            found.append(layout.place(state, step, found[-1] if found else None))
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
            "steps": [
                {
                    "caption": step.caption,
                    "arrows": [
                        {"from": source(a), "to": name(a.target), "bend": a.bend}
                        for a in step.arrows
                    ],
                }
                for step in steps
            ],
            "frames": [
                {
                    "atoms": [
                        {
                            "name": atom.name,
                            "symbol": atom.symbol,
                            "hydrogens": atom.hydrogens,
                            "charge": state.charges[i],
                            "lone_pairs": len(state.pairs_on(i)),
                            "position": [round(float(v), 3) + 0.0 for v in where[i]],
                        }
                        for i, atom in enumerate(state.atoms)
                    ],
                    "bonds": [
                        {"atoms": name(key), "order": order} for key, order in state.bonds.items()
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
        )
        for step in data["steps"]:
            rxn.step(step.get("caption"))
            for arrow in step["arrows"]:
                rxn.arrow(arrow["from"], arrow["to"], arrow.get("bend"))
        return rxn
