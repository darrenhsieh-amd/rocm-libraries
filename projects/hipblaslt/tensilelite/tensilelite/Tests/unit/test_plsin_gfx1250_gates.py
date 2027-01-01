# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""PostLoopStoreInNll gates on gfx1250: each case takes a group of plsin_gfx1250.yaml, flips one knob and checks
that the PLSIN key is turned off (the kernel is still built, without the PLSIN path) or that the solution is rejected
with the PLSIN diagnostic."""
import copy
from pathlib import Path

import pytest

import config_harness
from tensilelite.Common.DataType import DataType
from tensilelite.Common.ScaleAlphaVec import SCALE_ALPHA_DEVICE_SCALAR_BIT
from tensilelite.Components.PostLoopStoreInNll.plan import plsinOffReason, plsinRejectReason

pytestmark = pytest.mark.unit
_DIR = Path(__file__).resolve().parents[1] / "common/gemm/gfx12"
_MAIN = "plsin_gfx1250.yaml"
_NLL, _HPLR = 0, 10  # group indices in _MAIN: HalfPLR 0 (fp8 MT256x128), HalfPLR 1 / 2 (fp8 MT256x256)
_TDM_HPLR, _TDM_NLL = 19, 20  # bf16 TDMStoreInst, HalfPLR 2 / HalfPLR 0
_TDM_BROT_HPLR, _TDM_BROT_NLL = 25, 26  # fp8 TDMStoreInst + B-rotate, HalfPLR 1 / 2 and HalfPLR 0 PGR 2
_SK = "plsin_streamk_gfx1250.yaml"
_SK_NLL, _SK_CLUSTER, _SK_BROT = 0, 4, 6  # group indices in _SK: StreamK HalfPLR 0, ClusterDim 2x2, B-rotate
_SK_HPLR, _SK_HPLR_BROT, _SK_HPLR_EPI, _SK_HPLR_CLUSTER = 7, 8, 9, 10  # StreamK HalfPLR 1 / 2, + B-rotate, + run-time epilogue, + ClusterDim 2x2
_NT = {"LDSTrInst": True, "LDSSegmentBRotate": 0, "LDSSegmentInterleave": 0, "SourceSwap": False, "StoreVectorWidth": 8}


def _solve(capsys, config, index, problemType=None, **forks):
  """Solutions of the group's first fork permutation with the given knobs; returns (solutions, printed text)."""
  from tensilelite.BenchmarkBuild import runBuildStages
  from tensilelite.BenchmarkProblems import _candidateSolutionStages
  from tensilelite.BenchmarkStructs import BenchmarkProcess, constructForkPermutations
  from tensilelite.Common.Types import makeDebugConfig

  assembler, iim = config_harness._toolchain_for("gfx1250")
  path = _DIR / config
  yamlConfig = config_harness._load_config(path)
  problem = copy.deepcopy(config_harness._select_benchmark_problem(yamlConfig["BenchmarkProblems"], path, index, None))
  problem[0].update(problemType or {})
  params = problem[1]["ForkParameters"]
  for key, value in forks.items():
    entry = next((p for p in params if key in p), None)
    if entry is None:
      params.append({key: [value]})
    else:
      entry[key] = [value]
  debugConfig = makeDebugConfig(yamlConfig.get("GlobalParameters", {}))
  capsys.readouterr()
  with config_harness._isolated_globals_with_isa(iim):
    process = BenchmarkProcess(problem[0], problem[1], False)
    step = process[0]
    fork = next(iter(constructForkPermutations(step.forkParams, step.paramGroups)))
    stages = _candidateSolutionStages(process.problemType, step.constantParams, [fork], assembler, debugConfig, iim)
    solutions = runBuildStages([stages], 1)[0].result()
  return solutions, capsys.readouterr().out


OFF = [  # (id, config, group, ProblemType changes, fork changes): the kernel is built without the PLSIN path
  ("nt_halfplr", _MAIN, _HPLR, {"TransposeA": False, "TransposeB": True}, _NT),
  ("eight_stores_per_wmma", _MAIN, _NLL, None, {"StoreVectorWidth": 1}),
  ("scale_ab_scalar", _MAIN, _NLL, {"UseScaleAB": "Scalar"}, {}),
  ("grouped_gemm", _MAIN, _NLL, {"GroupedGemm": True}, {}),
  ("adaptive_gemm_ntab", _MAIN, _NLL, None, {"AdaptiveGemmNTAB": 1, "TDMFuse": 1, "LDSSegmentBRotate": 0}),
]
REJECT = [  # (id, config, group, ProblemType changes, fork changes, diagnostic)
  ("halfplr_3", _MAIN, _HPLR, None, {"HalfPLR": 3}, "HalfPLR 3 is not implemented yet"),
  ("halfplr_sia0", _MAIN, _HPLR, None, {"ScheduleIterAlg": 0}, "HalfPLR needs ScheduleIterAlg 4"),
  ("plr0", _MAIN, _NLL, None, {"PrefetchLocalRead": 0}, "PrefetchLocalRead 0"),
  ("dataparallel", _SK, _SK_NLL, None, {"TileProcessingStrategy": "DataParallel"},
   "persistent kernels other than StreamK (DataParallel) are not implemented yet"),
  ("streamk_dynamic_queue", _SK, _SK_NLL, None, {"WorkAssignment": "DynamicWorkQueue", "PrefetchGL2": 0},
   "StreamK with a DynamicWorkQueue / Hybrid assignment is not implemented yet"),
  ("streamk_hybrid", _SK, _SK_NLL, None, {"WorkAssignment": "Hybrid", "PrefetchGL2": 0},
   "StreamK with a DynamicWorkQueue / Hybrid assignment is not implemented yet"),
  ("streamk_tree_fixup", _SK, _SK_NLL, None, {"StreamKFixupTreeReduction": 1}, "StreamKFixupTreeReduction is not implemented yet"),
  ("streamk_xcc_mapping", _SK, _SK_NLL, None, {"PersistentXCCMapping": 2},
   "PersistentXCCMapping / StreamKXCCMapping is not implemented yet"),
  ("streamk_debug", _SK, _SK_NLL, None, {"DebugStreamK": 1},
   "DebugStreamK / DebugPersistentKernelLoopForever are not supported"),
]


@pytest.mark.parametrize("config, index", [(_MAIN, _NLL), (_MAIN, _HPLR), (_MAIN, _TDM_HPLR), (_MAIN, _TDM_NLL),
                                           (_MAIN, _TDM_BROT_HPLR), (_MAIN, _TDM_BROT_NLL), (_SK, _SK_NLL),
                                           (_SK, _SK_CLUSTER), (_SK, _SK_BROT), (_SK, _SK_HPLR), (_SK, _SK_HPLR_BROT),
                                           (_SK, _SK_HPLR_EPI), (_SK, _SK_HPLR_CLUSTER)],
                         ids=["nll", "halfplr", "tdm_store_halfplr", "tdm_store_nll", "tdm_store_brotate_halfplr",
                              "tdm_store_brotate_nll", "streamk", "streamk_cluster", "streamk_brotate", "streamk_halfplr",
                              "streamk_halfplr_brotate", "streamk_halfplr_epilogue", "streamk_halfplr_cluster"])
def test_plsin_gfx1250_accepted(capsys, config, index):
  solutions, out = _solve(capsys, config, index)
  assert len(solutions) == 1 and solutions[0]["PostLoopStoreInNll"] is True, out
  assert "PLSIN1" in str(solutions[0]), str(solutions[0])


@pytest.mark.parametrize("value", [-1, False], ids=["auto", "false"])
def test_plsin_gfx1250_off_unless_asked_for(capsys, value):
  """PostLoopStoreInNll -1 (the default) and False keep the gfx1250 kernel without the PLSIN store, under its old
  name."""
  solutions, out = _solve(capsys, _MAIN, _NLL, PostLoopStoreInNll=value)
  assert len(solutions) == 1 and solutions[0]["PostLoopStoreInNll"] is False, out
  assert "PLSIN" not in str(solutions[0]), str(solutions[0])


def test_plsin_gfx1250_gates_leave_other_archs():
  """On gfx950 the key belongs to the subtile store (Solution.assignPostLoopStoreInNll): these gates do not touch it."""
  from tensilelite.Components.PostLoopStoreInNll.plan import assignPlsin
  s = {"ISA": (9, 5, 0), "PostLoopStoreInNll": True}
  assignPlsin(s, lambda *args: pytest.fail("rejected"), False)
  assert s["PostLoopStoreInNll"] is True


@pytest.mark.parametrize("config, index, problemType, forks", [c[1:] for c in OFF], ids=[c[0] for c in OFF])
def test_plsin_gfx1250_turned_off(capsys, config, index, problemType, forks):
  solutions, out = _solve(capsys, config, index, problemType, **forks)
  assert len(solutions) == 1 and not solutions[0]["PostLoopStoreInNll"], out


@pytest.mark.parametrize("config, index, problemType, forks, why", [c[1:] for c in REJECT], ids=[c[0] for c in REJECT])
def test_plsin_gfx1250_rejected(capsys, config, index, problemType, forks, why):
  solutions, out = _solve(capsys, config, index, problemType, **forks)
  assert not solutions and ("PostLoopStoreInNll: " + why) in out, out


# (id, ProblemType changes, state changes, which check, diagnostic): one key flipped on a copy of an accepted HalfPLR 0
# solution's state. Most of these the solution checks reject before the PLSIN gates run, so the gates are read directly.
REASONS = [
  ("isa", None, {"ISA": (9, 5, 0)}, "off", "the ISA has no PLSIN store"),
  ("no_mfma", None, {"EnableMatrixInstruction": False}, "off", "needs MatrixInstruction"),
  ("subtile", None, {"UseSubtileImpl": True}, "off", "the subtile path has its own NLL store"),
  ("pgr0", None, {"PrefetchGlobalRead": 0}, "off", "no NLL"),
  ("source", None, {"KernelLanguage": "Source"}, "reject", "needs an Assembly kernel with BufferStore"),
  ("lsu", None, {"LocalSplitU": 2}, "reject", "LocalSplitU / WaveSplitK are not supported"),
  ("inner_unroll", None, {"InnerUnroll": 2}, "reject", "InnerUnroll > 1 is not implemented yet"),
  ("two_sums", {"NumIndicesSummation": 2}, None, "reject", "needs a single summation index"),
  ("sparse", {"Sparse": 1}, None, "reject", "complex and sparse are not supported"),
  ("f16_acc", {"ComputeDataType": DataType("h")}, None, "reject", "fp16 / bf16 accumulators are not supported yet"),
  ("bf16_acc", {"ComputeDataType": DataType("b")}, None, "reject", "fp16 / bf16 accumulators are not supported yet"),
  ("scale_ab_vector", {"UseScaleAB": "Vector"}, None, "reject", "UseScaleAB Vector is not supported"),
  ("scale_cd", {"UseScaleCD": True}, None, "reject", "UseScaleCD is not implemented yet"),
  ("bias_from_a", {"UseBias": 1, "BiasSrc": "A"}, None, "reject", "bias from A / B is not supported"),
  ("device_scalar_alpha", {"UseScaleAlphaVec": SCALE_ALPHA_DEVICE_SCALAR_BIT}, None, "reject",
   "device-scalar alpha (read through the ScaleAlphaVec pointer) is not supported"),
  ("use_e", {"UseE": True}, None, "reject", "AmaxD / E / Gradient / gate residual / peer D are not implemented yet"),
  ("gradient", {"Gradient": True}, None, "reject", "AmaxD / E / Gradient / gate residual / peer D are not implemented yet"),
  ("tr_shuffle", None, {"LDSTrStoreShuffle": 1}, "reject", "LDSTrStoreShuffle"),
  ("plr0", None, {"PrefetchLocalRead": 0}, "reject", "PrefetchLocalRead 0"),
  ("store_remap", None, {"StoreRemapVectorWidth": 4}, "reject", "StoreRemapVectorWidth is not supported"),
  ("dtv", None, {"DirectToVgprA": True}, "reject", "DirectToVgpr (two NLL copies) is not supported"),
  ("tail_in_nll", None, {"TailloopInNll": True}, "reject", "TailloopInNll and custom main-loop schedules"),
  ("fused_a2a", {"FusedA2A": "Enabled"}, None, "reject", "FusedA2A is not supported"),
  ("loop_model", None, {"UseLoopModel": True}, "reject", "UseLoopModel (its own NLL) is not implemented yet"),
  ("wmma_hi_prec_flip", None, {"WmmaHiPrec": "FlipNegate"}, "reject", "WmmaHiPrec is not supported yet"),
  ("wmma_hi_prec_double", None, {"WmmaHiPrec": "DoubleStep"}, "reject", "WmmaHiPrec is not supported yet"),
  ("buffer_store", None, {"TDMStoreInst": False}, "reject", "buffer_store is not implemented yet: needs TDMStoreInst"),
]


# (id, fork changes): every A / B rotate layout takes the PLSIN path (one accumulator permutation,
# KernelWriterAssembly._rotateAccSwaps)
ROTATES = [
  ("a_rotate", {"LDSSegmentARotate": 1, "LDSSegmentBRotate": 0, "MIWaveGroup": [1, 4]}),
  ("a_b_rotate", {"LDSSegmentARotate": 1, "LDSSegmentBRotate": 1, "MIWaveGroup": [1, 4]}),
  ("b_rotate_4x1", {"LDSSegmentBRotate": 1, "MIWaveGroup": [4, 1]}),
  ("b_rotate_odd_nv", {"LDSSegmentBRotate": 1, "MIWaveTile": [4, 3], "VectorWidthB": 1}),
]


@pytest.mark.parametrize("state", [c[1] for c in ROTATES], ids=[c[0] for c in ROTATES])
def test_plsin_gfx1250_rotate_not_rejected(capsys, state):
  solutions, out = _solve(capsys, _MAIN, _NLL)
  assert len(solutions) == 1, out
  s = copy.deepcopy(solutions[0]._state)
  s.update(state)
  assert plsinRejectReason(s) is None


@pytest.mark.parametrize("problemType, state, check, why", [c[1:] for c in REASONS], ids=[c[0] for c in REASONS])
def test_plsin_gfx1250_reason(capsys, problemType, state, check, why):
  """Each gate on its own: the diagnostic it gives when only its key changes."""
  solutions, out = _solve(capsys, _MAIN, _NLL)
  assert len(solutions) == 1, out
  s = copy.deepcopy(solutions[0]._state)
  for key, value in (problemType or {}).items():
    s["ProblemType"][key] = value
  s.update(state or {})
  reason = (plsinOffReason if check == "off" else plsinRejectReason)(s)
  assert reason is not None and reason.startswith(why), reason
