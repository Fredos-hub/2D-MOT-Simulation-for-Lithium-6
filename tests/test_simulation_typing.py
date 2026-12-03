"""util.simulation_typing Protocols must match the jitclasses they describe.

Every jitclass of a module is checked (new classes are picked up
automatically): each Protocol attribute exists in the jitclass spec with a
matching scalar kind / array dtype, and each Protocol method exists with the
same parameter names, order and defaults (the kernel calls with keywords).
"""

import inspect

import numpy as np
import pytest
from numba.core import types as nbt

import src.atoms as atoms
import src.interactions as interactions
import src.lasers as lasers
import src.magnetic_field as magnetic_field
import util.simulation_typing as st


def _jitclasses(module, marker=None):
    return [
        cls for _, cls in inspect.getmembers(module, inspect.isclass)
        if hasattr(cls, "class_type")
        and (marker is None or marker in cls.class_type.jit_methods)
    ]


IMPLEMENTATIONS = {
    st.ECSAtoms: _jitclasses(atoms),
    st.ECSLasers: _jitclasses(lasers),
    st.MagneticField: _jitclasses(magnetic_field, "calculate_magnetic_field"),
    st.LightAtomInteraction: _jitclasses(
        interactions, "calculate_transition_frequency_shift"
    ),
}
CASES = [
    pytest.param(proto, cls, id=f"{proto.__name__}-{cls.__name__}")
    for proto, classes in IMPLEMENTATIONS.items() for cls in classes
]
NUMBA_KIND = {int: nbt.Integer, float: nbt.Float}
NUMPY_DTYPE = {st.F64Array: np.float64, st.I32Array: np.int32}


def _protocol_methods(proto):
    return {
        name: fn for name, fn in vars(proto).items()
        if inspect.isfunction(fn) and not name.startswith("_")
    }


def _params(fn):
    """[(name, default)] without self."""
    return [
        (p.name, p.default)
        for p in list(inspect.signature(fn).parameters.values())[1:]
    ]


def test_every_protocol_has_implementations():
    for proto, classes in IMPLEMENTATIONS.items():
        assert classes, proto.__name__


@pytest.mark.parametrize("proto, cls", CASES)
def test_attributes_match_spec(proto, cls):
    struct = cls.class_type.struct
    for name, hint in proto.__annotations__.items():
        assert name in struct, f"{cls.__name__} has no field {name}"
        nb_type = struct[name]
        if hint in NUMBA_KIND:
            assert isinstance(nb_type, NUMBA_KIND[hint]), (name, nb_type)
        else:
            assert isinstance(nb_type, nbt.Array), (name, nb_type)
            assert np.dtype(str(nb_type.dtype)) == NUMPY_DTYPE[hint], (
                name, nb_type
            )


@pytest.mark.parametrize("proto, cls", CASES)
def test_methods_match_signatures(proto, cls):
    jit_methods = cls.class_type.jit_methods
    for name, fn in _protocol_methods(proto).items():
        assert name in jit_methods, f"{cls.__name__} has no method {name}"
        assert _params(jit_methods[name].py_func) == _params(fn), name
