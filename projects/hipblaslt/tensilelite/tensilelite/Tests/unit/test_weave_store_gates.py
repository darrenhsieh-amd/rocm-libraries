# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""WeaveStoreInNll gates on gfx1250: each case takes a group of weave_store_gfx1250.yaml, flips one knob and checks
that the weave key is turned off (the kernel is still built, without the weave path) or that the solution is rejected
with the weave diagnostic."""
import copy
from pathlib import Path

import pytest

import config_harness

pytestmark = pytest.mark.unit
_DIR = Path(__file__).resolve().parents[1] / "common/gemm/gfx12"
_MAIN = "weave_store_gfx1250.yaml"
_NLL = 0  # group index in _MAIN: fp8 MT256x128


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
  ("eight_stores_per_wmma", _MAIN, _NLL, None, {"StoreVectorWidth": 1}),
  ("grouped_gemm", _MAIN, _NLL, {"GroupedGemm": True}, {}),
  ("adaptive_gemm_ntab", _MAIN, _NLL, None, {"AdaptiveGemmNTAB": 1, "TDMFuse": 1, "LDSSegmentBRotate": 0}),
]
REJECT = [  # (id, config, group, ProblemType changes, fork changes, diagnostic)
  ("halfplr", _MAIN, _NLL, None, {"HalfPLR": 1}, "HalfPLR is not implemented yet"),
  ("tdm_store", _MAIN, _NLL, None, {"TDMStoreInst": True}, "TDMStoreInst is not implemented yet"),
  ("streamk", _MAIN, _NLL, None, {"StreamK": 3}, "persistent kernels (StreamK) are not implemented yet"),
]


@pytest.mark.parametrize("config, index", [(_MAIN, _NLL)], ids=["nll"])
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
