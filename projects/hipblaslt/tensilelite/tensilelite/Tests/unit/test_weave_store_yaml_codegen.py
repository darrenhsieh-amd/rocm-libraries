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
_CONFIGS = ("weave_store_gfx1250.yaml", "weave_store_streamk_gfx1250.yaml", "weave_store_alpha_gfx1250.yaml")
_GROUPS = [(config, index) for config in _CONFIGS for index, _ in config_harness.benchmark_problem_fingerprints(_DIR / config)]
_NO_OPT_NLL = 2  # weave_store_gfx1250.yaml group without OptNLL code (shadow init off)
# weave_ok's M / N edge terms: a branch to the ordinary path (HalfPLR 0) or an s_cselect (HalfPLR 1 / 2)
_EDGE_TERM = re.compile(r"label_WeaveNLL_End\w*\s+// jump if edges required|// fail if [MN] edge")
_ALPHA_VALU = re.compile(r"^\s*v_\w+ .*sgprAlpha\b", re.M)  # an instruction that multiplies by alpha


def _emit(config, index):
  """(kernels, [(name, source, error)]) of every configuration of the group, each checked to be a WeaveStoreInNll
  solution of its own."""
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
  return kernels, results


def _alphaStores(source, suffix):
  """(W_a1, W_aN) text of the weave path's two stores: from the alpha == 1 branch to the W_aN label, and from there
  to the end of the kernel or the persistent loop close."""
  label = "label_WeaveNLL_AlphaN" + suffix
  start, split = source.index(label), source.index(label + ":")
  return source[start:split], source[split:_storeEnd(source, split)]


def _storeEnd(source, start):
  return min(i for i in (source.find("s_endpgm", start), source.find("PersistentLoopClose", start), len(source)) if i >= 0)


def _checkAlphaStores(kernel, name, source):
  """Without OptNLL code each weave copy has W_a1 and W_aN behind an alpha == 1 test. With it, OptNLL (alpha == 1
  already) gets its own split with W_a1 only, in front of the OptNLL store when a run-time epilogue is compiled in,
  instead of it otherwise; the ordinary NLL split stores x alpha only."""
  from tensilelite.Components.WeaveStoreInNll import weaveEpilogueTerms
  for suffix in ("", "_Odd") if kernel["LDSSegmentBRotate"] else ("",):
    if "label_Summation_End_WeaveNLL_Opt:" not in source:
      a1, aN = _alphaStores(source, suffix)
      # CompactLoopStore: W_a1 reads the accumulators with plain v_mov (no M0-indexed loop copy)
      assert not (kernel["CompactLoopStore"] and "v_movrel" in a1), (name, suffix)
    else:
      assert "label_WeaveNLL_AlphaN" not in source, name
      opt = source.index("label_Summation_End_WeaveNLL%s_Opt:" % suffix)
      a1 = source[opt:_storeEnd(source, opt)]
      start = source.index("label_Summation_End_WeaveNLL%s:" % suffix)
      aN = source[start:_storeEnd(source, start)]
      # the OptNLL store stays only for tiles a run-time epilogue keeps off the weave path
      assert bool(weaveEpilogueTerms(kernel)) == ("label_Summation_End_OptNLL" in source), name
    assert not _ALPHA_VALU.search(a1) and _ALPHA_VALU.search(aN), (name, suffix)


@pytest.mark.parametrize("config, index", _GROUPS, ids=["%s:%u" % group for group in _GROUPS])
def test_every_weave_store_configuration_generates(config, index):
  """A benchmark run drops a configuration the solution checks reject or whose weave key is turned off without failing,
  so here every configuration of the group gives a WeaveStoreInNll solution no other configuration gives, and every
  kernel generates without an error code and contains the weave path. With B-rotate the path has one copy per SIMD pair,
  and the second copy assembles with the symbols from before the first (alpha is re-read from the kernel argument SGPR).
  The weave stores multiply by alpha only where alpha may differ from 1 (_checkAlphaStores)."""
  kernels, results = _emit(config, index)
  for (name, source, error), kernel in zip(results, kernels):
    assert error == 0 and "label_Summation_End_WeaveNLL" in source, (config, index, name, error)
    _checkAlphaStores(kernel, (config, index, name), source)
    # TDMStoreInst bounds the D store to D per tile, so edge tiles weave too
    assert len(_EDGE_TERM.findall(source)) == (0 if kernel["TDMStoreInst"] else 2), (config, index, name)
    if kernel["LDSSegmentBRotate"]:
      odd = source.index("label_WeaveNLL_End_Odd:")
      assert odd > source.index("label_Summation_End_WeaveNLL"), (config, index, name)
      if kernel["ProblemType"]["UseScaleAB"] == "Scalar":
        # pair 0 moves sgprAlpha to its scaled copy; pair 1 must see the original symbol again
        moved = source.rfind(".set sgprAlpha", 0, odd)
        assert moved > source.rfind("alpha x scale", 0, odd), (config, index, name)


def test_weave_store_long_alpha_branch(monkeypatch):
  """W_a1 past the reach of s_cbranch: the alpha == 1 test jumps to W_aN with a long branch."""
  from tensilelite.Components import WeaveStoreInNll
  monkeypatch.setattr(WeaveStoreInNll, "_SHORT_BRANCH_MAX_INSTS", 0)
  _, results = _emit("weave_store_gfx1250.yaml", _NO_OPT_NLL)
  for name, source, error in results:
    assert error == 0 and "label_WeaveNLL_AlphaN:" in source, (name, error)
    assert "s_cbranch_scc0 label_WeaveNLL_AlphaN " not in source, name


def test_weave_store_unknown_buffer_layout(monkeypatch):
  """Without the layout of the A / B buffers the last sub-iteration copy goes in front of the store prep, and both
  stores (W_a1, W_aN) follow it."""
  from tensilelite.Components import WeaveStoreInNll
  monkeypatch.setattr(WeaveStoreInNll, "_deadVgprRanges", lambda writer, kernel, lastSubIter: None)
  kernels, results = _emit("weave_store_gfx1250.yaml", 0)  # with and without OptNLL code (shadow init)
  for (name, source, error), kernel in zip(results, kernels):
    assert error == 0 and "label_Summation_End_WeaveNLL" in source, (name, error)
    _checkAlphaStores(kernel, name, source)
