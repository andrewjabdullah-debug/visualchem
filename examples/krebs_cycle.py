"""One turn of the citric acid (Krebs) cycle, with the mechanism of every step.

Run ``python krebs_cycle.py`` to save krebs_cycle.mp4 (a little over three minutes long). Add ``low`` for a
quick, rough copy. The mechanisms themselves are in krebs_steps.py.

visualchem has no view of a whole cycle, so the map between the steps is drawn here with Manim.
"""

import math
import shutil
import sys
import tempfile

import numpy as np
from krebs_steps import STEPS
from manim import (
    Create,
    FadeIn,
    FadeOut,
    ParametricFunction,
    Scene,
    Text,
    Triangle,
    VGroup,
    tempconfig,
)

from visualchem import Reaction
from visualchem.drawing import QUALITY, THEMES, Mechanism

THEME = THEMES["dark"]
INK, QUIET, GOLD, DIM = THEME.ink, THEME.quiet, THEME.arrow, "#39424F"

# Clockwise from the top: name, carbons that belong to the cycle, SMILES
STOPS = [
    ("Oxaloacetate", 4, "O=C(C(=O)[O-])CC(=O)[O-]"),
    ("Citrate", 6, "OC(CC(=O)[O-])(CC(=O)[O-])C(=O)[O-]"),
    ("Isocitrate", 6, "O[C@@H](C(=O)[O-])[C@@H](C(=O)[O-])CC(=O)[O-]"),
    ("\u03b1-Ketoglutarate", 5, "O=C(C(=O)[O-])CCC(=O)[O-]"),
    ("Succinyl-CoA", 4, "*SC(=O)CCC(=O)[O-]"),
    ("Succinate", 4, "[O-]C(=O)CCC(=O)[O-]"),
    ("Fumarate", 4, "[O-]C(=O)/C=C/C(=O)[O-]"),
    ("Malate", 4, "O[C@@H](CC(=O)[O-])C(=O)[O-]"),
]
# What each step takes in, what it does, and what it gives off for the tally
NOTES = [
    ("Citrate synthase", "Acetyl-CoA brings in two carbons", []),
    ("Aconitase", "The OH group moves over by one carbon", []),
    ("Isocitrate dehydrogenase", "Oxidation, and the first CO\u2082 leaves", ["NADH", "CO\u2082"]),
    ("\u03b1-Ketoglutarate dehydrogenase", "The second CO\u2082 leaves", ["NADH", "CO\u2082"]),
    ("Succinyl-CoA synthetase", "The thioester pays for a GTP", ["GTP"]),
    ("Succinate dehydrogenase", "Oxidation to a double bond", ["FADH\u2082"]),
    ("Fumarase", "Water adds to the double bond", []),
    ("Malate dehydrogenase", "Oxidation back to oxaloacetate", ["NADH"]),
]
TALLY = ["NADH", "FADH\u2082", "GTP", "CO\u2082"]
COLORS = {"NADH": "#7AA2FF", "FADH\u2082": "#FFB057", "GTP": "#7EE0A3", "CO\u2082": "#FF6B63"}


def words(text: str, size: float, color: str = INK, weight: str = "MEDIUM") -> Text:
    # Set large and scaled down, because Pango spaces small letters unevenly.
    return Text(text, font=FONT, font_size=72, color=color, weight=weight).scale(size / 72)


def spot(turn: float, wide: float, tall: float) -> np.ndarray:
    """A point on an ellipse, ``turn`` eighths of the way round, clockwise from the top."""
    angle = math.pi / 2 - turn * math.pi / 4
    return np.array([wide * math.cos(angle), tall * math.sin(angle), 0.0])


def segment(index: int, color: str) -> VGroup:
    """The arrow from one stop to the next."""

    def along(t: float) -> np.ndarray:
        return spot(t, 3.35, 1.62)

    line = ParametricFunction(along, t_range=[index + 0.14, index + 0.80], color=color)
    line.set_stroke(width=5)
    tip, back = along(index + 0.86), along(index + 0.80)
    head = Triangle(color=color, fill_opacity=1, stroke_width=0).scale(0.13)
    head.rotate(math.atan2(*(tip - back)[1::-1]) - math.pi / 2).move_to((tip + back) / 2)
    return VGroup(line, head)


def molecule(smiles: str, scale: float = 0.36) -> VGroup:
    names = {"*1": "CoA"} if "*" in smiles else None
    drawing = Mechanism(Reaction(smiles, ligands=names), carbons="lines", lone_pairs="none")
    drawing.scale = scale
    return drawing.moment(0)


FONT = Mechanism(Reaction("C")).font


class KrebsCycle(Scene):
    def construct(self) -> None:
        self.camera.background_color = THEME.background
        self.counts = dict.fromkeys(TALLY, 0)
        self.stops = VGroup()
        for index, (name, carbons, smiles) in enumerate(STOPS):
            drawn = molecule(smiles)
            label = VGroup(words(name, 19), words(f"{carbons} C", 16, QUIET)).arrange(buff=0.14)
            stop = VGroup(drawn, label.next_to(drawn, np.array([0, -1.0, 0]), buff=0.12))
            self.stops.add(stop.move_to(spot(index, 5.35, 2.95)))
        self.track = VGroup(*(segment(i, DIM) for i in range(8)))

        title = words("The Krebs cycle", 44, weight="SEMIBOLD")
        under = words("Eight reactions that take acetyl-CoA apart", 21, QUIET)
        opening = VGroup(title, under).arrange(np.array([0, -1.0, 0]), buff=0.2)
        self.play(FadeIn(opening), run_time=0.8)
        self.play(
            *(FadeIn(stop, run_time=0.3 + 0.2 * i) for i, stop in enumerate(self.stops)),
            *(Create(part, run_time=0.5 + 0.2 * i) for i, part in enumerate(self.track)),
        )
        self.wait(1.2)
        self.play(FadeOut(opening), run_time=0.4)

        for index, step in enumerate(STEPS):
            self.announce(index)
            step().play(self, carbons="lines", speed=1.45)
            self.play(*(FadeOut(m) for m in list(self.mobjects)), run_time=0.4)
            self.arrive(index)
        self.finish()

    def tally(self) -> VGroup:
        cells = VGroup()
        for name in TALLY:
            count = self.counts[name]
            color = COLORS[name] if count else DIM
            cell = VGroup(words(str(count), 34, color, "SEMIBOLD"), words(name, 17, color))
            cells.add(cell.arrange(np.array([0, -1.0, 0]), buff=0.1))
        for i, cell in enumerate(cells):
            cell.move_to([(i - 1.5) * 1.05, -0.72, 0])
        return cells

    def announce(self, index: int) -> None:
        """Light up the next arrow and name its enzyme."""
        enzyme, what, _ = NOTES[index]
        name = words(f"{index + 1}. {enzyme}", 24, GOLD, "SEMIBOLD").move_to([0, 0.55, 0])
        if name.width > 4.6:
            name.scale(4.6 / name.width)
        note = words(what, 18, QUIET).move_to([0, 0.12, 0])
        if index == 0:
            self.board = self.tally()
            self.add(self.board)
        lit = segment(index, GOLD)
        self.play(FadeIn(name), FadeIn(note), Create(lit[0]), FadeIn(lit[1]), run_time=0.8)
        self.wait(1.3)
        self.play(*(FadeOut(m) for m in list(self.mobjects)), run_time=0.4)

    def arrive(self, index: int) -> None:
        """Back to the map, with this step done and its products counted."""
        done = VGroup(*(segment(i, GOLD if i <= index else DIM) for i in range(8)))
        self.board = self.tally()
        self.play(FadeIn(self.stops), FadeIn(done), FadeIn(self.board), run_time=0.5)
        made = NOTES[index][2]
        if made:
            tokens = [words(name, 24, COLORS[name], "SEMIBOLD") for name in made]
            start = spot(index + 0.5, 2.5, 1.05)
            for i, token in enumerate(tokens):
                token.move_to(start + [0, 0.17 * (len(made) - 1) - 0.34 * i, 0])
            self.play(*(FadeIn(token, scale=0.6) for token in tokens), run_time=0.4)
            self.wait(0.3)
            goals = [self.board[TALLY.index(name)].get_center() for name in made]
            for name in made:
                self.counts[name] += 1
            board = self.tally()
            self.play(
                *(t.animate.move_to(g).set_opacity(0) for t, g in zip(tokens, goals)),
                FadeOut(self.board, run_time=0.7),
                FadeIn(board, run_time=0.7),
            )
            self.remove(*tokens)
            self.board = board
        self.wait(0.3)

    def finish(self) -> None:
        lines = VGroup(
            words("One turn", 30, weight="SEMIBOLD"),
            words("Two carbons in as acetyl-CoA, two out as CO\u2082", 18, QUIET),
        ).arrange(np.array([0, -1.0, 0]), buff=0.16)
        self.play(FadeIn(lines.move_to([0, 0.4, 0])), run_time=0.6)
        self.wait(3.5)


def save(path: str, quality: str = "high") -> None:
    width, height, rate = QUALITY[quality]
    with tempfile.TemporaryDirectory() as folder:
        settings = {
            "media_dir": folder,
            "pixel_width": width,
            "pixel_height": height,
            "frame_width": 8 * width / height,
            "frame_height": 8.0,
            "frame_rate": rate,
            "verbosity": "ERROR",
            "progress_bar": "none",
            "disable_caching": True,
        }
        with tempconfig(settings):
            film = KrebsCycle()
            film.render()
            shutil.copyfile(film.renderer.file_writer.movie_file_path, path)


if __name__ == "__main__":
    save("krebs_cycle.mp4", *sys.argv[1:2])
