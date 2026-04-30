import numpy as np

from agvm.frame import FrameTransform, build_grid, is_identity


def test_build_grid_centered_unit_square():
    X, Y = build_grid(64, 32)
    assert X.shape == (32, 64)
    assert Y.shape == (32, 64)
    # leftmost / rightmost columns are symmetric around 0
    assert X[0, 0] == -X[0, -1]
    # topmost / bottommost rows are symmetric around 0 (y increases downward)
    assert Y[0, 0] == -Y[-1, 0]
    # within bounds
    assert X.min() > -1.0 and X.max() < 1.0
    assert Y.min() > -1.0 and Y.max() < 1.0


def test_build_grid_y_increases_downward():
    X, Y = build_grid(8, 8)
    # row 0 (top) has the smallest (most negative) y; the bottom row the largest
    assert Y[0, 0] < Y[-1, 0]


def test_frame_transform_identity():
    assert is_identity(None)
    assert is_identity(FrameTransform())


def test_frame_transform_translate_scale_inverse():
    ft = FrameTransform(translate=(0.2, -0.1), scale=(0.5, 0.5))
    X, Y = build_grid(8, 8)
    Xl, Yl = ft.to_local(X, Y)
    # local frame is shifted and zoomed in 2x; identical rebuild from dict
    assert np.allclose(Xl, (X - 0.2) / 0.5)
    assert np.allclose(Yl, (Y + 0.1) / 0.5)
    rebuilt = FrameTransform.from_dict(ft.to_dict())
    assert rebuilt == ft


def test_grid_independent_of_pixel_size_within_bounds():
    """Two grids of different sizes both span ~[-1,1] symmetrically."""
    X1, Y1 = build_grid(16, 16)
    X2, Y2 = build_grid(128, 128)
    assert abs(X1.min() + X1.max()) < 1e-9   # symmetric about 0
    assert abs(X2.min() + X2.max()) < 1e-9
