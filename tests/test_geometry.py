from egyptian_id.geometry import clamp_box, digits_left_to_right, expand_box, expand_box_height


def test_clamp_box_keeps_inside_image():
    assert clamp_box([-5, -5, 120, 90], 100, 80) == (0, 0, 100, 80)


def test_expand_box_height_grows_around_centre_and_clamps():
    assert expand_box_height((10, 40, 50, 60), 2.0, 200) == (10, 30, 50, 70)
    assert expand_box_height((10, 0, 50, 20), 3.0, 25) == (10, 0, 50, 25)


def test_expand_box_all_sides():
    assert expand_box((40, 40, 60, 60), 0.5, 100, 100) == (30, 30, 70, 70)
    assert expand_box((0, 0, 10, 10), 1.0, 15, 15) == (0, 0, 15, 15)


def test_digits_are_ordered_by_x_position():
    assert digits_left_to_right([("3", 30.0), ("1", 10.0), ("2", 20.0)]) == "123"
    assert digits_left_to_right([]) == ""
