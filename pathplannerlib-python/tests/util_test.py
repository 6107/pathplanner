from pathplannerlib.util import *

def test_float_lerp():
    assert float_lerp(1.0, 2.0, 0.5) == 1.5
    assert float_lerp(-1.0, 2.0, 0.5) == 0.5
    assert float_lerp(-3.0, -1.0, 0.5) == -2.0
