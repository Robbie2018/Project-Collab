import numpy as np

from blur.blurring import blur_region, is_region_blurred
from blur.types import BBox


def textured_frame(h=200, w=200):
    rng = np.random.default_rng(7)
    return rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8).copy()


def test_blur_destroys_detail():
    frame = textured_frame()
    original = frame.copy()
    bbox = BBox(50, 50, 150, 150)
    blur_region(frame, bbox)
    assert is_region_blurred(original, frame, bbox)


def test_blur_covers_margin_beyond_bbox():
    """Pixels just outside the bbox (within margin) must also change."""
    frame = textured_frame()
    original = frame.copy()
    bbox = BBox(80, 80, 120, 120)
    blur_region(frame, bbox, margin_frac=0.35)
    ring = frame[70:80, 80:120]
    ring_orig = original[70:80, 80:120]
    assert not np.array_equal(ring, ring_orig)


def test_pixels_outside_margin_untouched():
    frame = textured_frame()
    original = frame.copy()
    blur_region(frame, BBox(80, 80, 120, 120), margin_frac=0.35)
    assert np.array_equal(frame[:40, :40], original[:40, :40])


def test_bbox_at_frame_edge_does_not_crash():
    frame = textured_frame()
    for bbox in [
        BBox(0, 0, 30, 30),
        BBox(170, 170, 200, 200),
        BBox(-10, -10, 20, 20),  # partially out of frame
        BBox(190, 190, 230, 230),
    ]:
        blur_region(frame, bbox)


def test_degenerate_bbox_is_noop():
    frame = textured_frame()
    original = frame.copy()
    blur_region(frame, BBox(50, 50, 50, 50))
    assert np.array_equal(frame, original)


def test_tiny_bbox():
    frame = textured_frame()
    blur_region(frame, BBox(10, 10, 13, 13))  # smaller than pixelate blocks


def test_unblurred_region_reports_not_blurred():
    frame = textured_frame()
    bbox = BBox(50, 50, 150, 150)
    assert not is_region_blurred(frame, frame.copy(), bbox)


def test_flat_region_counts_as_blurred():
    """A region with no detail can't leak identity."""
    frame = np.full((100, 100, 3), 128, dtype=np.uint8)
    assert is_region_blurred(frame, frame.copy(), BBox(10, 10, 50, 50))
