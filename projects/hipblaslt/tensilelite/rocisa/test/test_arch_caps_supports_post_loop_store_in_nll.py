# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""SupportsPostLoopStoreInNll: the ISAs with the PostLoopStoreInNll store of the non-subtile kernels
(tensilelite Components/PostLoopStoreInNll/). An implementation gate, not a hardware limit: exact
(12, 5, 0), other ISAs are not validated yet.

archCapsForIsa is pure (no init/setKernel/assembler needed), so the cap is checked directly.
"""

import pytest

import rocisa

# isa, expected SupportsPostLoopStoreInNll (True only on gfx1250 (12, 5, 0))
_CASES = [
    ((9, 0, 8),  0),
    ((9, 4, 2),  0),
    ((9, 5, 0),  0),  # gfx950: PostLoopStoreInNll is the subtile store
    ((11, 0, 0), 0),
    ((12, 0, 0), 0),
    ((12, 5, 0), 1),  # gfx1250
    ((12, 5, 1), 0),  # exact (12, 5, 0): not validated on gfx1251
]


@pytest.mark.parametrize("isa, expected", _CASES, ids=lambda v: str(v))
def test_supports_post_loop_store_in_nll_gfx1250_only(isa, expected):
    caps = rocisa.archCapsForIsa(isa)
    assert caps["SupportsPostLoopStoreInNll"] == expected, (
        f"SupportsPostLoopStoreInNll on gfx{isa} = {caps['SupportsPostLoopStoreInNll']}, expected {expected}"
    )
