# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Codegen check over the weave_store yamls: every configuration they list is a WeaveStoreInNll solution of its own,
and every kernel generates with the weave path in it."""
import re
from pathlib import Path

import pytest

import config_harness

pytestmark = pytest.mark.unit
_DIR = Path(__file__).resolve().parents[1] / "common/gemm/gfx12"
_GROUPS = [(config, index) for config in ("weave_store_gfx1250.yaml",)
           for index, _ in config_harness.benchmark_problem_fingerprints(_DIR / config)]


def _checkClusterWeaveEntry(name, source):
  """HalfPLR with a cluster barrier: the weave block skips the loop copy that would run the last k step, so each
  weave entry (copy 0: the fall-through into the shared block, copy c: stub c) runs that copy's cluster handshake."""
  if "label_WeaveNLL_Stub1:" not in source or "s_barrier_signal -3" not in source:
    return
  loop = source[source.index("label_LoopBeginL:"):source.index("label_LoopEndL:")]
  copies = re.split(r"s_cbranch_scc1 label_LoopEndL\b", loop)
  assert len(copies) == 3, name
  entries = [source[source.index("label_WeaveNLL_Stub2 "):source.index("label_WeaveNLL_Shared:")]]
  for c in (1, 2):
    start = source.index("label_WeaveNLL_Stub%u:" % c)
    entries.append(source[start:source.index("s_branch label_WeaveNLL_Shared", start)])
  for c in range(3):
    signals = copies[c].count("s_barrier_signal -3")
    assert entries[c].count("s_barrier_signal -3") == signals, (name, c)
    assert entries[c].count("s_barrier_wait -3") == signals, (name, c)


@pytest.mark.parametrize("config, index", _GROUPS, ids=["%s:%u" % group for group in _GROUPS])
def test_every_weave_store_configuration_generates(config, index):
  """A benchmark run drops a configuration the solution checks reject or whose weave key is turned off without failing,
  so here every configuration of the group gives a WeaveStoreInNll solution no other configuration gives, and every
  kernel generates without an error code and contains the weave path. With B-rotate the path has one copy per SIMD pair,
  and the second copy assembles with the symbols from before the first (alpha is re-read from the kernel argument SGPR)."""
  from tensilelite.BenchmarkProblems import _generateForkedSolutions
  from tensilelite.BenchmarkStructs import BenchmarkProcess, constructForkPermutations
  from tensilelite.Common.Types import DebugConfig, makeDebugConfig
  from tensilelite.create_library.run import generateKernelObjectsFromSolutions
  from tensilelite.KernelWriterAssembly import KernelWriterAssembly

  assembler, iim = config_harness._toolchain_for("gfx1250")
  path = _DIR / config
  yamlConfig = config_harness._load_config(path)
  problem = config_harness._select_benchmark_problem(yamlConfig["BenchmarkProblems"], path, index, None)
  debugConfig = makeDebugConfig(yamlConfig.get("GlobalParameters", {}))
  with config_harness._isolated_globals_with_isa(iim):
    process = BenchmarkProcess(problem[0], problem[1], False)
    step = process[0]
    solutions = []
    for fork in constructForkPermutations(step.forkParams, step.paramGroups):
      forked = _generateForkedSolutions(process.problemType, step.constantParams, [fork], assembler, debugConfig, iim)
      assert len(forked) == 1 and forked[0]["WeaveStoreInNll"], (config, index, fork)
      solutions += forked
    assert len(set(solutions)) == len(solutions), (config, index, [str(solution) for solution in solutions])
    kernels = generateKernelObjectsFromSolutions(solutions)
    results = config_harness._ch.emit_prepared_kernels(KernelWriterAssembly(assembler, DebugConfig()), kernels,
                                                       splitGSU=False, canonical=False)
  assert kernels and len(results) == len(kernels)
  for (name, source, error), kernel in zip(results, kernels):
    assert error == 0 and "label_Summation_End_WeaveNLL" in source, (config, index, name, error)
    _checkClusterWeaveEntry((config, index, name), source)
    if kernel["LDSSegmentBRotate"]:
      odd = source.index("label_WeaveNLL_End_Odd:")
      assert odd > source.index("label_Summation_End_WeaveNLL"), (config, index, name)
      if kernel["ProblemType"]["UseScaleAB"] == "Scalar":
        # pair 0 moves sgprAlpha to its scaled copy; pair 1 must see the original symbol again
        moved = source.rfind(".set sgprAlpha", 0, odd)
        assert moved > source.rfind("alpha x scale", 0, odd), (config, index, name)
