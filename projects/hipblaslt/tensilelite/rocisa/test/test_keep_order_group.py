# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The keepOrder group (Module("keepOrder")): on both conversion paths (rocisa direct and logical
IR) every instruction inside it, and only those, reaches the StinkyTofu IR with mod.keep_order,
also the halves of an instruction legalization splits (ds_load_b192 on gfx1250)."""

import os
import re
import shutil

import pytest
import rocisa
from rocisa.code import Module, SignatureBase
from rocisa.container import DSModifiers, vgpr
from rocisa.instruction import DSLoadB128, DSLoadB192, SEndpgm

_ISA = (12, 5, 0)

pytestmark = pytest.mark.skipif(
    not rocisa.isSupportedByStinkyTofu(_ISA),
    reason=f"gfx{''.join(str(v) for v in _ISA)} not registered in StinkyTofu BackendRegistry",
)


@pytest.fixture(scope="module", autouse=True)
def _isa_context():
    rocm_path = os.environ.get("ROCM_PATH", "/opt/rocm")
    search_path = os.pathsep.join([
        os.path.join(rocm_path, "bin"),
        os.path.join(rocm_path, "lib", "llvm", "bin"),
    ])
    assembler = shutil.which("amdclang++", path=search_path) or "amdclang++"
    rocisa.rocIsa.getInstance().init(_ISA, assembler, False)
    rocisa.rocIsa.getInstance().setKernel(_ISA, 32)


def _load(cls, dst, num):
    return cls(dst=vgpr(dst, num), src=vgpr(100), ds=DSModifiers(offset=0))


@pytest.mark.parametrize("viaLogicalIR", [True, False], ids=["logical", "direct"])
def test_keep_order_group_marks_its_instructions(tmp_path, monkeypatch, viaLogicalIR):
    loop = Module("loopWithPrefetch")
    loop.add(_load(DSLoadB128, 80, 4))
    group = Module("keepOrder")
    group.add(_load(DSLoadB128, 8, 4))
    group.add(_load(DSLoadB192, 12, 6))
    loop.add(group)
    loop.add(_load(DSLoadB128, 84, 4))
    top = Module("k")
    top.add(loop)
    top.add(SEndpgm())
    top.setParent()
    sig = SignatureBase(
        kernelName="k",
        kernArgsVersion=1,
        codeObjectVersion="4",
        groupSegmentSize=0,
        sgprWorkGroup=(1, 1, 0),
        vgprWorkItem=0,
        flatWorkGroupSize=64,
        numSgprPreload=0,
    )
    # The region pipeline writes the IR before the DAG scheduler to <region>-before_passes.txt in
    # the current directory.
    monkeypatch.chdir(tmp_path)
    st = rocisa.toStinkyTofuModule(
        top, _ISA, "k", signature=sig,
        options={"OptLevel": 1, "LowerViaLogicalIR": viaLogicalIR, "TileA0": 16, "TileB0": 16,
                 "TileM0": 16, "PrintBeforePass": "StinkyDAGSchedulerPass"},
    )
    st.runOptimizationPipeline()

    dumps = list(tmp_path.glob("loopWithPrefetch*-before_passes.txt"))
    assert len(dumps) == 1, dumps
    marked = {}
    for line in dumps[0].read_text().splitlines():
        m = re.match(r"\s*v\[(\d+):\d+\] = \"st\.ds_load_b\d+\"", line)
        if m:
            marked[int(m.group(1))] = "mod.keep_order" in line
    # ds_load_b192 v[12:17] is split (v[12:15] + v[16:17]); both halves stay in the group.
    assert marked == {80: False, 8: True, 12: True, 16: True, 84: False}, marked
