# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""WeaveStoreInNll gates on gfx1250: each case takes a group of weave_store_gfx1250.yaml (or the StreamK one), flips one
knob and checks that the weave key is turned off (the kernel is still built, without the weave path) or that the solution
is rejected with the weave diagnostic."""
import copy
from pathlib import Path

import pytest

import config_harness

pytestmark = pytest.mark.unit
_DIR = Path(__file__).resolve().parents[1] / "common/gemm/gfx12"
_MAIN, _SK = "weave_store_gfx1250.yaml", "weave_store_streamk_gfx1250.yaml"
_NLL, _HPLR = 0, 10  # group indices in _MAIN: HalfPLR 0 (fp8 MT256x128), HalfPLR 1 / 2 (fp8 MT256x256)
_TDM_HPLR, _TDM_NLL = 19, 20  # bf16 TDMStoreInst, HalfPLR 2 / HalfPLR 0
_NT = {"LDSTrInst": True, "LDSSegmentBRotate": 0, "LDSSegmentInterleave": 0, "SourceSwap": False, "StoreVectorWidth": 8}


def _solve(capsys, config, index, problemType=None, **forks):
  """Solutions of the group's first fork permutation with the given knobs; returns (solutions, printed text)."""
  from tensilelite.BenchmarkProblems import _generateForkedSolutions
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
    solutions = _generateForkedSolutions(process.problemType, step.constantParams, [fork], assembler, debugConfig, iim)
  return solutions, capsys.readouterr().out


OFF = [  # (id, config, group, ProblemType changes, fork changes): the kernel is built without the weave path
  ("nt_halfplr", _MAIN, _HPLR, {"TransposeA": False, "TransposeB": True}, _NT),
  ("halfplr_tdmsi_brotate", _MAIN, _HPLR, None, {"TDMStoreInst": True, "LDSSegmentBRotate": 1}),
  ("nll_tdmsi_brotate", _MAIN, _NLL, None, {"TDMStoreInst": True, "LDSSegmentBRotate": 1, "PrefetchGlobalRead": 2}),
  ("eight_stores_per_wmma", _MAIN, _NLL, None, {"StoreVectorWidth": 1}),
  ("scale_ab_scalar", _MAIN, _NLL, {"UseScaleAB": "Scalar"}, {}),
  ("grouped_gemm", _MAIN, _NLL, {"GroupedGemm": True}, {}),
  ("adaptive_gemm_ntab", _MAIN, _NLL, None, {"AdaptiveGemmNTAB": 1, "TDMFuse": 1, "LDSSegmentBRotate": 0}),
]
REJECT = [  # (id, config, group, ProblemType changes, fork changes, diagnostic)
  ("halfplr_3", _MAIN, _HPLR, None, {"HalfPLR": 3}, "HalfPLR 3 is not implemented yet"),
  ("halfplr_sia0", _MAIN, _HPLR, None, {"ScheduleIterAlg": 0}, "HalfPLR needs ScheduleIterAlg 4"),
  ("streamk_halfplr", _MAIN, _HPLR, None, {"StreamK": 3}, "HalfPLR with a persistent kernel is not implemented yet"),
  ("streamk_tdm_store", _MAIN, _TDM_NLL, None, {"StreamK": 3}, "TDMStoreInst with a persistent kernel is not implemented yet"),
  ("data_parallel_persistent", _SK, 0, None, {"TileProcessingStrategy": "DataParallel"},
   "persistent kernels other than StreamK are not implemented"),
  ("streamk_pap", _SK, 0, None, {"PrefetchAcrossPersistent": 1}, "PrefetchAcrossPersistent with StreamK is on hold"),
]


@pytest.mark.parametrize("config, index", [(_MAIN, _NLL), (_MAIN, _HPLR), (_MAIN, _TDM_HPLR), (_MAIN, _TDM_NLL), (_SK, 0)],
                         ids=["nll", "halfplr", "tdm_store_halfplr", "tdm_store_nll", "streamk"])
def test_weave_store_accepted(capsys, config, index):
  solutions, out = _solve(capsys, config, index)
  assert len(solutions) == 1 and solutions[0]["WeaveStoreInNll"], out


@pytest.mark.parametrize("config, index, problemType, forks", [c[1:] for c in OFF], ids=[c[0] for c in OFF])
def test_weave_store_turned_off(capsys, config, index, problemType, forks):
  solutions, out = _solve(capsys, config, index, problemType, **forks)
  assert len(solutions) == 1 and not solutions[0]["WeaveStoreInNll"], out


@pytest.mark.parametrize("config, index, problemType, forks, why", [c[1:] for c in REJECT], ids=[c[0] for c in REJECT])
def test_weave_store_rejected(capsys, config, index, problemType, forks, why):
  solutions, out = _solve(capsys, config, index, problemType, **forks)
  assert not solutions and ("WeaveStoreInNll: " + why) in out, out
