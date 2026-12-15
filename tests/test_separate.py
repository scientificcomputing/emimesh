"""separate_cells: contacts removed, pieces kept and connected, no new pinch, and blocks
with origin equal to the whole image; with and without the prepass."""

import multiprocessing

import numpy as np
import pytest
from imagemesh.pinches import _pinched_cubes
from nbmorph import separate_labels
from scipy import ndimage as ndi

from emimesh.process_image_data import opdict
from emimesh.separate import contact_mask, separate_cells


def pieces(img):
    """6-connected pieces per label."""
    return {int(v): ndi.label(img == v)[1] for v in np.unique(img) if v}


def check(before, after):
    assert not contact_mask(after).any()
    assert pieces(after) == pieces(before)
    assert not (_pinched_cubes(after) & ~_pinched_cubes(before)).any()


def crossing(n=13, h=6):
    img = np.zeros((n, n, h), np.int64)
    img[:, n // 2, 1] = 1
    img[n // 2, :, 2] = 2
    return img


@pytest.fixture(scope="module")
def cells():
    """Two crossings of one-voxel lines, and a short line on the face of a block."""
    a = np.zeros((40, 30, 12), np.int64)
    a[2:16, 8, 3] = 1
    a[8, 2:16, 4] = 2
    a[20:38, 18, 6] = 3
    a[29, 10:28, 7] = 4
    a[22:36, 2:9, 2:10] = 5
    a[24:32, 9, 5] = 6
    return a


def test_crossing_processes():
    """Neither contact voxel of two crossing lines can be emptied: one line is rerouted."""
    img = crossing()
    out = separate_cells(img, prepass=False, verbose=False)
    check(img, out)
    assert (out != img).sum() == 8


@pytest.mark.parametrize("prepass", [True, False])
def test_cells(cells, prepass):
    out, stats = separate_cells(cells, prepass=prepass, verbose=False, return_stats=True)
    check(cells, out)
    assert stats[-1]["touching"] == 0
    assert (stats[0]["round"] == "prepass") == prepass


def test_block_equals_whole(cells):
    whole = separate_cells(cells, prepass=False, verbose=False)
    lo, hi, halo = np.array([20, 0, 0]), np.array([40, 30, 12]), 12
    wlo, whi = np.maximum(lo - halo, 0), np.minimum(hi + halo, cells.shape)
    block = separate_cells(
        cells[tuple(slice(a, b) for a, b in zip(wlo, whi))],
        prepass=False,
        origin=tuple(wlo),
        verbose=False,
    )
    core = tuple(slice(a - w, b - w) for a, b, w in zip(lo, hi, wlo))
    np.testing.assert_array_equal(block[core], whole[tuple(slice(a, b) for a, b in zip(lo, hi))])


def test_threads_equal_serial(cells):
    np.testing.assert_array_equal(
        separate_cells(cells, num_threads=2, verbose=False), separate_cells(cells, verbose=False)
    )


@pytest.fixture(scope="module")
def dense():
    """A dense packing of 60 cells (Voronoi regions of random seeds), no ECS."""
    rng = np.random.default_rng(0)
    shape = (48, 48, 24)
    seeds = rng.uniform(0, 1, (60, 3)) * shape
    grid = np.stack(np.meshgrid(*[np.arange(n) + 0.5 for n in shape], indexing="ij"), -1)
    d = ((grid[..., None, :] - seeds) ** 2).sum(-1)
    return (d.argmin(-1) + 1).astype(np.int64)


def test_dense(dense):
    """Densely packed cells: every contact removed, no cell lost or split, no pinch."""
    out, stats = separate_cells(dense, verbose=False, return_stats=True)
    assert stats[0]["round"] == "prepass"
    assert not contact_mask(out).any()
    assert not _pinched_cubes(out).any()
    assert set(pieces(out)) == set(pieces(dense))
    assert all(n == 1 for n in pieces(out).values())


def test_dense_block_equals_whole(dense):
    whole = separate_cells(dense, verbose=False)
    lo, hi, halo = np.array([24, 0, 0]), np.array([48, 48, 24]), 24
    wlo, whi = np.maximum(lo - halo, 0), np.minimum(hi + halo, dense.shape)
    block = separate_cells(
        dense[tuple(slice(a, b) for a, b in zip(wlo, whi))], origin=tuple(wlo), verbose=False
    )
    core = tuple(slice(a - w, b - w) for a, b, w in zip(lo, hi, wlo))
    np.testing.assert_array_equal(block[core], whole[tuple(slice(a, b) for a, b in zip(lo, hi))])


def test_process_image_passes_threads(monkeypatch):
    """process_image gives separate_cells its num_threads and origin."""
    from imagemesh.image import np2pv

    from emimesh import process_image_data as pid

    seen = {}

    def fake(img, **kw):
        seen.update(kw)
        return img

    monkeypatch.setitem(pid.opdict, "separate_cells", fake)
    img = np.zeros((6, 6, 6), np.int64)
    img[1:3, 1:3, 1:3] = 7
    pid.process_image(np2pv(img, (1, 1, 1)), dx=1, operations=[["separate_cells"]], num_threads=3)
    assert seen["num_threads"] == 3 and "origin" in seen


def test_operations():
    assert opdict["separate_cells"] is separate_cells
    assert opdict["separate_labels"] is separate_labels


@pytest.mark.parametrize("op", ["separate_labels", "separate_cells"])
def test_process_image_windows_agree(dense, op):
    """Overlapping windows processed with keep_ids agree in their common core, although
    process_image's sequential labels differ between them (the separation's tie-breaks
    depend on label values, so it gets the input ids)."""
    from imagemesh.image import np2pv

    from emimesh.process_image_data import process_image

    rng = np.random.default_rng(1)
    ids = np.sort(rng.choice(10**9, dense.max() + 1, replace=False)) + 2
    body = ids[dense]
    body[:, :, :2] = 0  # a little ECS

    def proc(lo, hi):
        sl = tuple(slice(a, b) for a, b in zip(lo, hi))
        grid = np2pv(body[sl], (1, 1, 1))
        grid.origin = lo
        out, *_ = process_image(grid, dx=1, operations=[[op]], keep_ids=True)
        return np.asarray(out["data"]).reshape(np.array(out.dimensions) - 1, order="F")

    whole = proc((0, 0, 0), body.shape)
    win = proc((16, 0, 0), body.shape)  # drops the cells left of x = 16 from the labels
    np.testing.assert_array_equal(win[40 - 16 :], whole[40:])


def test_separate_cells_side():
    """Only the symmetric ("both") and the label rule are offered."""
    img = np.zeros((4, 4, 4), np.int64)
    with pytest.raises(ValueError):
        separate_cells(img, side="smooth")


def test_pool_without_fork(monkeypatch):
    """The pool on a platform that has no fork (Windows) gives the serial result.

    Only Windows takes that branch, so nothing else here would exercise it: a
    regression in it would stay hidden until Windows CI ran. Pretending fork does
    not exist runs the same code path everywhere. It also checks what spawn needs
    and fork does not -- the initializer, the task function and every payload have
    to pickle -- which is what breaks in practice."""
    real = multiprocessing.get_context

    def no_fork(method=None):
        if method == "fork":  # what Windows raises
            raise ValueError("cannot find context for 'fork'")
        return real(method)

    monkeypatch.setattr(multiprocessing, "get_all_start_methods", lambda: ["spawn"])
    monkeypatch.setattr(multiprocessing, "get_context", no_fork)
    img = np.zeros((24, 24, 24), np.int64)
    img[2:22, 2:22, 2:11] = 1
    img[2:22, 2:22, 11:22] = 2
    img[6:10, 6:10, 9:13] = 1  # a corner contact the fast passes cannot separate
    spawned = separate_cells(img, num_threads=2, verbose=False)
    np.testing.assert_array_equal(spawned, separate_cells(img, num_threads=1, verbose=False))
    assert not contact_mask(spawned).any()
