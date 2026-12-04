"""Counter-based kernel RNG: Philox4x32-10 (Salmon et al., SC'11, Random123).

Every kernel draw is a pure function of (kernel seed, atom id, step, draw
index): results do not depend on thread count or scheduling, and a run
resumes from a checkpoint without stored generator state.
"""

import numpy as np
from numba import njit, uint64

_M32 = np.uint64(0xFFFFFFFF)
_S32 = np.uint64(32)
_MUL0 = np.uint64(0xD2511F53)
_MUL1 = np.uint64(0xCD9E8D57)
_WEYL0 = np.uint64(0x9E3779B9)
_WEYL1 = np.uint64(0xBB67AE85)
_INV53 = 1.0 / 9007199254740992.0
_KERNEL_TAG = 0x6B65726E  # 'kern': separates kernel stream from sampling

WARMUP_STEP = np.uint64(2**63)  # warmup draws use their own counter range


def kernel_seed(random_seed: int) -> np.uint64:
    """64-bit kernel key derived from the config's random_seed."""
    ss = np.random.SeedSequence([int(random_seed), _KERNEL_TAG])
    return ss.generate_state(1, dtype=np.uint64)[0]


@njit
def philox4x32(c0, c1, c2, c3, k0, k1):
    """Philox4x32-10 block; 32-bit words carried in uint64."""
    for r in range(10):
        if r > 0:
            k0 = (k0 + _WEYL0) & _M32
            k1 = (k1 + _WEYL1) & _M32
        p0 = _MUL0 * c0
        p1 = _MUL1 * c2
        c0, c1, c2, c3 = (
            (p1 >> _S32) ^ c1 ^ k0,
            p1 & _M32,
            (p0 >> _S32) ^ c3 ^ k1,
            p0 & _M32,
        )
    return c0, c1, c2, c3


@njit(inline="always")
def keyed_uniform(seed_k, atom_id, step, draw, block):
    """Uniform in [0, 1) for draw `draw` of `atom_id` in `step`.

    Returns (u, block). One block holds two 53-bit doubles: an even draw
    computes it, the next odd draw reuses it, so draws of one atom-step must
    come in order 0, 1, 2, ... with `block` passed along.
    """
    if draw & 1 == 0:
        block = philox4x32(
            step & _M32,
            step >> _S32,
            uint64(draw >> 1),
            seed_k >> _S32,
            seed_k & _M32,
            uint64(atom_id),
        )
    i = 2 * (draw & 1)
    hi = block[i] >> np.uint64(5)
    lo = block[i + 1] >> np.uint64(6)
    return (hi * 67108864.0 + lo) * _INV53, block
