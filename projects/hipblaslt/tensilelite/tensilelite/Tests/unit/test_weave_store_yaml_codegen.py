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


def _storeEnd(source, start):
  return min(i for i in (source.find("s_endpgm", start), source.find("PersistentLoopClose", start), len(source)) if i >= 0)


def _checkWeaveStores(kernel, name, source):
  """The weave store has no alpha multiply: weave_ok holds alpha == 1 (OptNLL's guard does for its own split), and each
  weave copy is a single store. With OptNLL code, its split comes in front of the OptNLL store when a run-time epilogue
  is compiled in, instead of it otherwise."""
  from tensilelite.Components.WeaveStoreInNll import weaveEpilogueTerms
  assert "label_WeaveNLL_AlphaN" not in source, name
  assert "alpha != 1: the weave store" in source or "fail unless alpha == 1" in source, name
  if "label_Summation_End_WeaveNLL_Opt:" in source:
    # the OptNLL store stays only for tiles a run-time epilogue keeps off the weave path
    assert bool(weaveEpilogueTerms(kernel)) == ("label_Summation_End_OptNLL" in source), name
  for opt in ("", "_Opt") if "label_Summation_End_WeaveNLL_Opt:" in source else ("",):
    for suffix in ("", "_Odd") if kernel["LDSSegmentBRotate"] else ("",):
      start = source.index("label_Summation_End_WeaveNLL%s%s:" % (suffix, opt))
      store = source[start:_storeEnd(source, start)]
      assert not _ALPHA_VALU.search(store), (name, suffix, opt)
      # CompactLoopStore: the weave store reads the accumulators with plain v_mov (no M0-indexed loop copy)
      assert not (kernel["CompactLoopStore"] and "v_movrel" in store), (name, suffix, opt)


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
  and the second copy assembles with the symbols from before the first. The weave store has no alpha multiply
  (_checkWeaveStores)."""
  kernels, results = _emit(config, index)
  for (name, source, error), kernel in zip(results, kernels):
    assert error == 0 and "label_Summation_End_WeaveNLL" in source, (config, index, name, error)
    _checkWeaveStores(kernel, (config, index, name), source)
    _checkClusterWeaveEntry((config, index, name), source)
    # TDMStoreInst bounds the D store to D per tile, so edge tiles weave too
    assert len(_EDGE_TERM.findall(source)) == (0 if kernel["TDMStoreInst"] else 2), (config, index, name)
    if kernel["LDSSegmentBRotate"]:
      odd = source.index("label_WeaveNLL_End_Odd:")
      assert odd > source.index("label_Summation_End_WeaveNLL"), (config, index, name)


def test_weave_store_long_branches(monkeypatch):
  """A weave path past the reach of s_cbranch: weave_ok's alpha == 1 term jumps to the ordinary path with a long
  branch."""
  from tensilelite.Components import WeaveStoreInNll
  monkeypatch.setattr(WeaveStoreInNll, "_SHORT_BRANCH_MAX_INSTS", 0)
  kernels, results = _emit("weave_store_gfx1250.yaml", 0)
  for (name, source, error), kernel in zip(results, kernels):
    assert error == 0 and "label_Summation_End_WeaveNLL" in source, (name, error)
    lines = source.split("\n")
    after = [lines[i + 1] for i, line in enumerate(lines[:-1]) if line.startswith("s_cmp_eq_u32 s[sgprAlpha]")]
    # weave_ok's alpha term: skip the s_setpc_b64 to the ordinary path when alpha == 1
    assert any(line.startswith("s_cbranch_scc1 label_NoBranch") for line in after), name
    assert "alpha != 1: the weave store" not in source, name


def test_weave_store_unknown_buffer_layout(monkeypatch):
  """Without the layout of the A / B buffers the last sub-iteration copy goes in front of the store prep, and the
  store follows it."""
  from tensilelite.Components import WeaveStoreInNll
  monkeypatch.setattr(WeaveStoreInNll, "_deadVgprRanges", lambda writer, kernel, lastSubIter: None)
  kernels, results = _emit("weave_store_gfx1250.yaml", 0)
  for (name, source, error), kernel in zip(results, kernels):
    assert error == 0 and "label_Summation_End_WeaveNLL" in source, (name, error)
    _checkWeaveStores(kernel, name, source)
