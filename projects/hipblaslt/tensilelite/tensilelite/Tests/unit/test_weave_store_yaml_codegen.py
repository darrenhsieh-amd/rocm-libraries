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
# weave_ok's M / N edge terms (none any more): a branch to the ordinary path (HalfPLR 0) or an s_cselect (HalfPLR 1 / 2)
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


def _weaveStores(kernel, source):
  """(split, pair, store code) of every weave store. Each split (ordinary NLL / HalfPLR "", OptNLL "_Opt") has one store
  prep; with B-rotate it is followed by the SIMD pair branch, and pair 1's store starts at its own label."""
  stores = []
  for opt in ("", "_Opt") if "label_Summation_End_WeaveNLL_Opt:" in source else ("",):
    starts = [("", "label_Summation_End_WeaveNLL%s:" % opt)]
    if kernel["LDSSegmentBRotate"]:
      starts.append(("_Odd", "label_WeaveNLL_End_Odd%s:" % opt))
    for pair, label in starts:
      start = source.index(label) + len(label)
      stores.append((opt, pair, source[start:_storeEnd(source, start)]))
  return stores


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
  for opt, pair, store in _weaveStores(kernel, source):
    assert not _ALPHA_VALU.search(store), (name, pair, opt)
    # CompactLoopStore: the weave store reads the accumulators with plain v_mov (no M0-indexed loop copy)
    assert not (kernel["CompactLoopStore"] and "v_movrel" in store), (name, pair, opt)


def _checkEdgeStore(kernel, name, source):
  """Without TDMStoreInst the weave store bounds its edge tiles (weave_ok has no M / N edge term, only M % store width
  and the store span): every D store of the ordinary NLL / HalfPLR split takes the store's SGPR offset (SrdD's base
  stays, num_records ends at column N) and a lane address bounded at M."""
  assert not _EDGE_TERM.findall(source), name
  if kernel["TDMStoreInst"]:
    return
  assert "M % store width" in source and "num_records ends at column N" in source, name
  # the store offset steps over all MT1 columns: weave_ok holds MT1 x ldd x bpe < 2^32 (branch or s_cselect form)
  assert re.search(r"MT1 x ldd x bpe (>= 2\^32: the store offset would wrap|< 2\^32)", source), name
  span = kernel["MacroTile1"] * int(kernel["ProblemType"]["DestDataType"].numBytes())
  assert set(re.findall(r"s_mul_hi_u32 s\d+, s\[sgprStrideD\w+\], (\d+)\s+// MT1 x ldd x bpe", source)) == {str(span)}, name
  for opt, pair, store in _weaveStores(kernel, source):
    if opt:
      continue  # OptNLL takes no edge tile
    stores = re.findall(r"^\s*buffer_store_\w+ v\[[^\]]+\], (v\[[^\]]+\]|v\d+), s\[sgprSrdD:sgprSrdD\+3\], (\S+) offen", store, re.M)
    assert stores and all(soff != "null" for _, soff in stores), (name, pair)
    assert "store offset" in store, (name, pair)
    # every D store takes an address bounded at M (one v_cndmask per row offset, none left unbounded)
    bounded = set(re.findall(r"^\s*v_cndmask_b32 (v\[[^\]]+\]|v\d+), BufferOOB, .*past M", store, re.M))
    assert bounded and {vaddr for vaddr, _ in stores} <= bounded, (name, pair, bounded)


@pytest.mark.parametrize("config, index", _GROUPS, ids=["%s:%u" % group for group in _GROUPS])
def test_every_weave_store_configuration_generates(config, index):
  """A benchmark run drops a configuration the solution checks reject or whose weave key is turned off without failing,
  so here every configuration of the group gives a WeaveStoreInNll solution no other configuration gives, and every
  kernel generates without an error code and contains the weave path. With B-rotate one store prep is followed by one
  copy + store per SIMD pair. The weave store has no alpha multiply (_checkWeaveStores)."""
  kernels, results = _emit(config, index)
  for (name, source, error), kernel in zip(results, kernels):
    assert error == 0 and "label_Summation_End_WeaveNLL" in source, (config, index, name, error)
    _checkWeaveStores(kernel, (config, index, name), source)
    # edge tiles weave too: TDMStoreInst bounds its store by tensor_dim, the buffer_store weave bounds its own
    _checkEdgeStore(kernel, (config, index, name), source)
    if kernel["LDSSegmentBRotate"]:
      # one store prep per split, in front of the SIMD pair branch
      assert "label_Summation_End_WeaveNLL_Odd" not in source, (config, index, name)
      for opt in ("", "_Opt") if "label_Summation_End_WeaveNLL_Opt:" in source else ("",):
        prep = source.index("label_Summation_End_WeaveNLL%s:" % opt)
        branch = source.index("s_cbranch_scc1 label_WeaveNLL_End_Odd%s " % opt)
        assert prep < branch < source.index("label_WeaveNLL_End_Odd%s:" % opt), (config, index, name, opt)
        # every wave meets the same workgroup barriers: as many in pair 0's arm as in pair 1's
        odd = source.index("label_WeaveNLL_End_Odd%s:" % opt)
        oddEnd = _storeEnd(source, odd)
        assert source.count("s_barrier_wait", branch, odd) == source.count("s_barrier_wait", odd, oddEnd), \
          (config, index, name, opt)
      if kernel["TDMStoreInst"]:
        # both TDM store barriers sit in each SIMD pair path, kept (not placed by the planner)
        for opt, pair, store in _weaveStores(kernel, source):
          assert "WeaveStoreInNll fence: all waves are done with the main-loop LDS" in store, (config, index, name, opt, pair)
          assert "WeaveStoreInNll fence: every wave has staged" in store, (config, index, name, opt, pair)
    if kernel["TDMStoreInst"]:
      # the TDM descriptor reads no accumulator: built once per split, in the store prep, before the first staging store
      for opt, pair, store in _weaveStores(kernel, source):
        built = store.count("set type field to 2(image)")
        assert built == (0 if pair else 1), (config, index, name, opt, pair, built)
        assert pair or store.index("set type field to 2(image)") < store.index("// stage D element"), (config, index, name, opt)


@pytest.mark.parametrize("config, index", [("weave_store_gfx1250.yaml", 0), ("weave_store_gfx1250.yaml", 10),
                                           ("weave_store_streamk_gfx1250.yaml", 5)], ids=["nll", "halfplr", "streamk_epilogue"])
def test_weave_store_long_branches(monkeypatch, config, index):
  """A weave path past the reach of s_cbranch: every weave_ok branch to the ordinary path is a long branch (HalfPLR:
  the dispatch to the stubs; StreamK with a run-time epilogue: the epilogue and K-tail terms too)."""
  from tensilelite.Components import WeaveStoreInNll
  monkeypatch.setattr(WeaveStoreInNll, "_SHORT_BRANCH_MAX_INSTS", 0)
  kernels, results = _emit(config, index)
  for (name, source, error), kernel in zip(results, kernels):
    assert error == 0 and "label_Summation_End_WeaveNLL" in source, (name, error)
    # (B-rotate's branch to the odd-wave copy spans one weave path only and stays short)
    assert not re.search(r"s_cbranch_scc[01] label_WeaveNLL_End(_Opt)?\s", source), name
    if kernel["HalfPLR"]:
      continue
    lines = source.split("\n")
    after = [lines[i + 1] for i, line in enumerate(lines[:-1]) if line.startswith("s_cmp_eq_u32 s[sgprAlpha]")]
    # weave_ok's alpha term: skip the s_setpc_b64 to the ordinary path when alpha == 1
    assert any(line.startswith("s_cbranch_scc1 label_NoBranch") for line in after), name
    assert "alpha != 1: the weave store" not in source, name


def test_weave_store_halfplr_block_per_loop_copy():
  """HalfPLR: every loop copy has a weave block of its own, in loop copy order, each with its own store, so no
  register moves run in front of a shared block."""
  kernels, results = _emit("weave_store_gfx1250.yaml", 10)
  checked = 0
  for (name, source, error), kernel in zip(results, kernels):
    assert error == 0, (name, error)
    if not kernel["HalfPLR"]:
      continue
    assert "WeaveNLL_Stub" not in source, name
    copies = sorted(int(c) for c in re.findall(r"^label_WeaveNLL_Copy(\d+):", source, re.M))
    assert copies and copies == list(range(1, len(copies) + 1)), (name, copies)
    starts = [source.index("label_WeaveNLL_Shared:")] + [source.index("label_WeaveNLL_Copy%u:" % c) for c in copies]
    assert starts == sorted(starts), name
    for c in copies:
      assert "label_Summation_End_WeaveNLL_C%u:" % c in source, (name, c)
    checked += 1
  assert checked, "no HalfPLR kernel in the group"


def test_weave_store_unknown_buffer_layout(monkeypatch):
  """Without the layout of the A / B buffers the last sub-iteration copy goes in front of the store prep, and the
  store follows it."""
  from tensilelite.Components import WeaveStoreInNll
  monkeypatch.setattr(WeaveStoreInNll, "_deadVgprRanges", lambda writer, kernel, lastSubIter: None)
  kernels, results = _emit("weave_store_gfx1250.yaml", 0)
  for (name, source, error), kernel in zip(results, kernels):
    assert error == 0 and "label_Summation_End_WeaveNLL" in source, (name, error)
    _checkWeaveStores(kernel, name, source)
