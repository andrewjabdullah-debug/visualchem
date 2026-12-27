import av
import numpy as np
import pytest

from visualchem import Reaction
from visualchem.drawing import Mechanism
from visualchem.layout import Motion


@pytest.fixture
def rxn():
    made = Reaction("[OH-]", "CBr", show_h="C1", title="SN2")
    made.arrow("O1", "C1")
    made.arrow("C1-Br1", "Br1")
    return made


def test_atoms_keep_their_distance(rxn):
    for where in rxn.positions():
        apart = np.linalg.norm(where[:, None] - where[None], axis=2)
        assert apart[np.triu_indices(len(where), 1)].min() > 0.6


def test_carbon_turns_inside_out(rxn):
    before, after = rxn.positions()
    carbon, up = rxn.atoms.index("C1"), rxn.atoms.index("H1")
    assert before[up, 0] < before[carbon, 0]
    assert after[up, 0] > after[carbon, 0]


def test_everything_stays_inside_the_frame(rxn):
    drawing = Mechanism(rxn)
    for t in (0, 0.3, 0.6, 1):
        picture = drawing.moment(0, t)
        assert picture.width < 13 and picture.height < 6


def test_saves_a_video_and_a_still(rxn, tmp_path):
    assert rxn.image(tmp_path / "a.png").stat().st_size > 1000
    assert rxn.animate(tmp_path / "a.mp4", quality="low", speed=8).stat().st_size > 1000


def test_rejects_unknown_options(rxn, tmp_path):
    with pytest.raises(ValueError, match="quality"):
        rxn.animate(tmp_path / "a.mp4", quality="best")
    with pytest.raises(ValueError, match="mp4"):
        rxn.animate(tmp_path / "a.avi")


def test_old_frames_do_not_linger(rxn, tmp_path):
    """The arrows are gone once the atoms have moved."""
    path = rxn.animate(tmp_path / "a.mp4", quality="low", speed=4)
    with av.open(str(path)) as video:
        frames = [f.to_ndarray(format="rgb24").astype(int) for f in video.decode(video=0)]
    yellow = [((f[..., 0] > 200) & (f[..., 1] > 170) & (f[..., 2] < 120)).sum() for f in frames]
    assert max(yellow) > 100
    assert yellow[-1] == 0
    assert yellow[len(frames) * 7 // 10] == 0


@pytest.mark.parametrize(
    ("carbons", "written"),
    [("lines", set()), ("ends", {"C1", "C4"}), ("all", {"C1", "C2", "C3", "C4"})],
)
def test_carbon_styles(carbons, written):
    drawing = Mechanism(Reaction("CCCC"), carbons=carbons)
    assert {drawing.states[0].atoms[i].name for i in drawing.labelled} == written


def test_line_style_still_writes_a_lone_carbon():
    drawing = Mechanism(Reaction("[OH-]", "CBr"), carbons="lines")
    assert 1 in drawing.labelled


def test_rings_are_not_squashed_on_the_way():
    rxn = Reaction("CC(=O)[CH-]C", "O=Cc1ccccc1")
    rxn.arrow("C3 lone pair", "C5")
    rxn.arrow("C5=O2", "O2")
    start, end = rxn.positions()
    ring = [rxn.atoms.index(f"C{n}") for n in range(6, 12)]
    middle = Motion(rxn.states[1], start, end).at(0.5)[ring]
    across = [np.linalg.norm(middle[i] - middle[i + 3]) for i in range(3)]
    assert min(across) > 1.8


def test_triple_bonds_are_straight():
    where = Reaction("CC#N").positions()[0]
    first, second = where[0] - where[1], where[2] - where[1]
    assert np.dot(first, second) == pytest.approx(-1, abs=0.02)
