"""The fly-through camera path (pure Python) and its place in the scene and the Blender runner."""

import math

import numpy as np
import pytest

from urban.flythrough import CLEAR_RADIUS, CLEARANCE, _max_near, check_flight, clearance_map, flight_path
from urban.generate import TownSpec, make_generated_town
from urban.geom2d import point_in_polygon
from urban.scene import render_scene, scene_payload
from urban.streets import StreetSettings
from urban.terrain import TerrainSettings
from tests.test_scene_render import fake_blender  # noqa: F401  (fixture)
from tests.test_urban import FAKE_PLANTS, box_mesh


@pytest.fixture(scope="module", params=[("flat", 0), ("hill_town", 6)])
def flown(request):
    kind, seed = request.param
    ts = None if kind == "flat" else TerrainSettings(kind=kind)
    town, parts = make_generated_town(TownSpec(streets=StreetSettings(), seed=seed, terrain=ts), plants=FAKE_PLANTS)
    return town, parts["plan"], flight_path(town, parts["plan"], seconds=6, fps=24)


def arrays(f):
    loc = np.array([fr["location"] for fr in f["frames"]])
    tgt = np.array([fr["target"] for fr in f["frames"]])
    return loc, tgt


def test_one_frame_per_tick_all_finite(flown):
    _, _, f = flown
    assert len(f["frames"]) == 144 and f["fps"] == 24 and f["seconds"] == 6.0
    loc, tgt = arrays(f)
    assert np.isfinite(loc).all() and np.isfinite(tgt).all()
    check_flight(f)
    scene_payload({}, [], cameras={"flythrough": f})                # a scene accepts it


def test_same_town_same_flight(flown):
    town, plan, f = flown
    assert flight_path(town, plan, seconds=6, fps=24) == f


def test_camera_clears_every_roof_and_crown(flown):
    town, _, f = flown
    loc, _ = arrays(f)
    near = _max_near(clearance_map(town), loc[:, :2], CLEAR_RADIUS)
    ok = ~np.isfinite(near) | (loc[:, 2] >= near + CLEARANCE - 0.01)
    assert ok.all()
    assert np.isfinite(near).any()                                   # it does fly over the town


def test_camera_stays_above_the_ground(flown):
    town, _, f = flown
    loc, _ = arrays(f)
    hf = town.heightfield
    ground = np.array([hf(x, y) if hf is not None else 0.0 for x, y, _ in loc])
    assert (loc[:, 2] - ground).min() >= 20.0


def test_comes_in_from_outside_and_ends_round_the_centre(flown):
    _, plan, f = flown
    loc, tgt = arrays(f)
    R = plan.settings.radius
    assert not point_in_polygon(float(loc[0, 0]), float(loc[0, 1]), plan.boundary)
    assert np.linalg.norm(loc[-1, :2] - np.array(plan.centre)) < 0.35 * R
    assert np.linalg.norm(tgt[-1, :2] - np.array(plan.centre)) < 1.0   # looking at the centre at the end
    assert loc[0, 2] > loc[len(loc) // 2, 2]                          # it comes down from high up


def test_smooth_motion(flown):
    _, _, f = flown
    loc, tgt = arrays(f)
    step = np.linalg.norm(np.diff(loc, axis=0), axis=1)
    assert step.max() < 3.0 * step.mean()                            # no jumps
    d = tgt - loc
    d /= np.linalg.norm(d, axis=1)[:, None]
    turn = np.degrees(np.arccos(np.clip((d[1:] * d[:-1]).sum(1), -1, 1)))
    assert turn.max() < 6.0                                          # degrees of view turn a frame
    assert (d[:, 2] < 0).all()                                       # always looking down at the town


def test_bad_flights_are_refused():
    good = {"fps": 24, "frames": [{"location": [0, 0, 10], "target": [1, 0, 0]}] * 2}
    check_flight(good)
    for bad, msg in [({"frames": "x"}, "needs"), ({**good, "fps": 0}, "fps"), ({"frames": good["frames"][:1]}, "at least 2"),
                     ({"frames": [{"location": [0, 0, math.nan], "target": [1, 0, 0]}] * 2}, "location"),
                     ({"frames": [{"location": [0, 0, 1], "target": [0, 0, 1]}] * 2}, "own location")]:
        with pytest.raises(ValueError, match=msg):
            scene_payload({}, [], cameras={"flythrough": bad})


def test_flight_path_arguments(flown):
    town, plan, _ = flown
    with pytest.raises(ValueError, match="seconds"):
        flight_path(town, plan, seconds=0.5)
    with pytest.raises(ValueError, match="fps"):
        flight_path(town, plan, fps=0)


def test_render_scene_runs_the_flythrough_view(fake_blender, tmp_path):  # noqa: F811
    flight = {"fps": 24, "frames": [{"location": [0, -50, 30], "target": [0, 0, 0]}] * 3}
    scene = scene_payload({"a": box_mesh()}, [("a", {})], cameras={"flythrough": flight})
    res = render_scene(scene, tmp_path, views=("flythrough",), run_id="f1")
    assert set(res.renders) == {"flythrough"}
    with pytest.raises(ValueError, match="needs a flight"):
        render_scene(scene_payload({"a": box_mesh()}, [("a", {})]), tmp_path, views=("flythrough",))
