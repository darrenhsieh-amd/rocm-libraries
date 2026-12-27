# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Codegen check over the PLSIN gfx1250 yamls: every configuration they list is a PostLoopStoreInNll solution of its own,
and every kernel generates with the PLSIN path in it."""
import re
from pathlib import Path

import pytest

import config_harness
from tensilelite.ExecutionPolicy import isPersistent

pytestmark = pytest.mark.unit
_DIR = Path(__file__).resolve().parents[1] / "common/gemm/gfx12"
_CONFIGS = ("plsin_gfx1250.yaml", "plsin_alpha_gfx1250.yaml", "plsin_streamk_gfx1250.yaml")
_GROUPS = [(config, index) for config in _CONFIGS for index, _ in config_harness.benchmark_problem_fingerprints(_DIR / config)]
# An M / N edge term in plsin_ok (a branch to the ordinary path or an s_cselect): there is none, the TDM store bounds
# edge tiles to D
_EDGE_TERM = re.compile(r"label_PostLoopStore_End\w*\s+// jump if edges required|// fail if [MN] edge")
_ALPHA_VALU = re.compile(r"^\s*v_\w+ .*sgprAlpha\b", re.M)  # an instruction that multiplies by alpha


def _emit(config, index):
  """(kernels, [(name, source, error)]) of every configuration of the group, each checked to be a PostLoopStoreInNll
  solution of its own."""
  from tensilelite.BenchmarkBuild import runBuildStages
  from tensilelite.BenchmarkProblems import _candidateSolutionStages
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
      stages = _candidateSolutionStages(process.problemType, step.constantParams, [fork], assembler, debugConfig, iim)
      forked = runBuildStages([stages], 1)[0].result()
      assert len(forked) == 1 and forked[0]["PostLoopStoreInNll"], (config, index, fork)
      solutions += forked
    assert len(set(solutions)) == len(solutions), (config, index, [str(solution) for solution in solutions])
    kernels = generateKernelObjectsFromSolutions(solutions)
    results = config_harness._ch.emit_prepared_kernels(KernelWriterAssembly(assembler, DebugConfig()), kernels,
                                                       splitGSU=False, canonical=False)
  assert kernels and len(results) == len(kernels)
  return kernels, results


def _storeEnd(source, start):
  return min(i for i in (source.find("s_endpgm", start), source.find("PersistentLoopClose", start), len(source)) if i >= 0)


def _plsinStores(kernel, source):
  """(split, pair, store code) of every PLSIN store. Each split (ordinary NLL / HalfPLR "", OptNLL "_Opt") has one store
  prep; with A / B rotate it is followed by the SIMD pair branch, and pair 1's store starts at its own label."""
  stores = []
  for opt in ("", "_Opt") if "label_Summation_End_PostLoopStore_Opt:" in source else ("",):
    starts = [("", "label_Summation_End_PostLoopStore%s:" % opt)]
    if kernel["LDSSegmentARotate"] or kernel["LDSSegmentBRotate"]:
      starts.append(("_Odd", "label_PostLoopStore_End_Odd%s:" % opt))
    for pair, label in starts:
      start = source.index(label) + len(label)
      stores.append((opt, pair, source[start:_storeEnd(source, start)]))
  return stores


def _checkPlsinStores(kernel, name, source):
  """The PLSIN store has no alpha multiply: plsin_ok holds alpha == 1 (OptNLL's guard does for its own split), and each
  PLSIN copy is a single store. With OptNLL code, its split comes in front of the OptNLL store when a run-time epilogue
  is compiled in, instead of it otherwise."""
  from tensilelite.Components.PostLoopStoreInNll.emit import plsinEpilogueTerms
  assert "label_PostLoopStore_AlphaN" not in source, name
  assert "alpha != 1: the PLSIN store" in source or "fail unless alpha == 1" in source, name
  if "label_Summation_End_PostLoopStore_Opt:" in source:
    # the OptNLL store stays only for tiles a run-time epilogue keeps off the PLSIN path
    assert bool(plsinEpilogueTerms(kernel)) == ("label_Summation_End_OptNLL" in source), name
  for opt, pair, store in _plsinStores(kernel, source):
    assert not _ALPHA_VALU.search(store), (name, pair, opt)
    # CompactLoopStore: the PLSIN store reads the accumulators with plain v_mov (no M0-indexed loop copy)
    assert not (kernel["CompactLoopStore"] and "v_movrel" in store), (name, pair, opt)


@pytest.mark.parametrize("config, index", _GROUPS, ids=["%s:%u" % group for group in _GROUPS])
def test_every_plsin_gfx1250_configuration_generates(config, index):
  """A benchmark run drops a configuration the solution checks reject or whose PLSIN key is turned off without failing,
  so here every configuration of the group gives a PostLoopStoreInNll solution no other configuration gives, and every
  kernel generates without an error code and contains the PLSIN path. With A / B rotate one store prep is followed by one
  copy + store per SIMD pair. The PLSIN store has no alpha multiply (_checkPlsinStores)."""
  kernels, results = _emit(config, index)
  for (name, source, error), kernel in zip(results, kernels):
    assert error == 0 and "label_Summation_End_PostLoopStore" in source, (config, index, name, error)
    _checkPlsinStores(kernel, (config, index, name), source)
    if kernel["TileProcessingStrategy"] == "StreamK":
      _checkStreamK(kernel, (config, index, name), source)
    if kernel["HalfPLR"]:
      _checkSingleStep(kernel, (config, index, name), source, required=config == "plsin_gfx1250.yaml")
    # the TDM store bounds the D store to D per tile, so edge tiles take the PLSIN path too
    assert kernel["TDMStoreInst"] and not _EDGE_TERM.findall(source), (config, index, name)
    if kernel["LDSSegmentARotate"] or kernel["LDSSegmentBRotate"]:
      # one store prep per split, in front of the SIMD pair branch
      assert "label_Summation_End_PostLoopStore_Odd" not in source, (config, index, name)
      for opt in ("", "_Opt") if "label_Summation_End_PostLoopStore_Opt:" in source else ("",):
        prep = source.index("label_Summation_End_PostLoopStore%s:" % opt)
        branch = source.index("s_cbranch_scc1 label_PostLoopStore_End_Odd%s " % opt)
        assert prep < branch < source.index("label_PostLoopStore_End_Odd%s:" % opt), (config, index, name, opt)
        # every wave meets the same workgroup barriers: as many in pair 0's arm as in pair 1's
        odd = source.index("label_PostLoopStore_End_Odd%s:" % opt)
        oddEnd = _storeEnd(source, odd)
        assert source.count("s_barrier_wait", branch, odd) == source.count("s_barrier_wait", odd, oddEnd), \
          (config, index, name, opt)
      # both TDM store barriers sit in each SIMD pair path, kept (not placed by the planner)
      for opt, pair, store in _plsinStores(kernel, source):
        assert "PostLoopStoreInNll fence: all waves are done with the main-loop LDS" in store, (config, index, name, opt, pair)
        assert "PostLoopStoreInNll fence: every wave has staged" in store, (config, index, name, opt, pair)
    # the TDM descriptor reads no accumulator: built once per split, in the store prep, before the first staging store
    for opt, pair, store in _plsinStores(kernel, source):
      built = store.count("set type field to 2(image)")
      assert built == (0 if pair else 1), (config, index, name, opt, pair, built)
      assert pair or store.index("set type field to 2(image)") < store.index("// stage D element"), (config, index, name, opt)


_WMMA = re.compile(r"^v_wmma\w*", re.M)


def _checkSingleStep(kernel, name, source, required):
  """HalfPLR: a single k step leaves the InitC clone (StinkyTofu, sub-iteration 0) for PLSIN block 0, right after the
  block's copy of the clone's last WMMA (RegionClonePass adds the jump only where that is safe; every kernel of
  plsin_gfx1250.yaml qualifies). The clone and the block run the same WMMAs up to the join, so none runs twice."""
  join = "label_PostLoopStore_Shared_SingleStep"
  if kernel["InitCIterWmma"] != 1 or (join + ":") not in source:
    assert not required or kernel["InitCIterWmma"] != 1, (name, "no single k step jump")
    assert ("s_cbranch_scc1 " + join) not in source, name
    return
  clone = source.index("label_InitCIterWmma_label_LoopBeginL_0:")
  tail = source.index("s_branch label_InitCIterWmma_target_0", clone)
  assert ("s_cbranch_scc1 " + join) in source[clone:tail], name
  block = source.index("label_PostLoopStore_Shared:")
  joinAt = source.index(join + ":")
  assert block < joinAt < source.index("label_PostLoopStore_Copy1:"), name
  assert len(_WMMA.findall(source[clone:tail])) == len(_WMMA.findall(source[block:joinAt])), name


def _checkStreamK(kernel, name, source):
  """StreamK: plsin_ok also asks for a whole, real tile (a phantom cluster peer only with ClusterDim); every PLSIN path
  ends with a long branch to the loop close (no s_endpgm, no cluster barrier), and the tile completion waits for the
  PLSIN path's TDM store before the next tile writes LDS."""
  cluster = any(d > 1 for d in kernel["ClusterDim"])
  halfPlr = bool(kernel["HalfPLR"])
  for tag in re.findall(r"^label_Summation_End_PostLoopStore(\w*):", source, re.M):
    label = "label_Summation_End_PostLoopStore" + tag
    start = source.index(label + ":")
    # the StreamK terms of plsin_ok sit right in front of the PLSIN path (HalfPLR: in the plsin_ok value in front of
    # the main loop, as s_cselect folds): parallel reduction, then (branches) the Beta term, phantom, start, end
    okStart = source.rindex("synchronizer?", 0, start)
    okCode = source[okStart:start]
    for term in ("does wg start tile?", "does wg finish tile?"):
      assert term in okCode, (name, label, term)
    # a parallel reduction never takes the PLSIN path, whatever its split (no skTiles term)
    assert "skTiles == 1 ?" not in okCode, (name, label)
    if halfPlr:
      assert "fail unless not a parallel reduction" in okCode, (name, label)
      assert "fail unless the last part of the tile" in okCode and "counterL<=plsinExit" in okCode, (name, label)
    else:
      assert "AddressFlags == 0: a parallel reduction keeps its store" in okCode, (name, label)
      # the parallel reduction overwrites Beta's SGPR with its partial index: the Beta term reads it only past the
      # parallel-reduction branch
      if kernel["ProblemType"]["UseBeta"]:
        assert source.rindex("Beta == 0", 0, start) > okStart, (name, label)
    # HalfPLR: no phantom term (the cluster leaves the loop together); the flush skips the phantom peer's store instead
    if halfPlr:
      assert "phantom tile?" not in source[okStart - 400:okStart], (name, label)
    else:
      assert ("phantom tile?" in okCode) == cluster, (name, label)
    # the split up to its end label (HalfPLR: up to the next loop copy's block): one store, or with A / B rotate one per
    # SIMD pair, each with its own long branch
    ends = [source.find("label_PostLoopStore_End%s:" % tag, start)]
    if halfPlr:  # the copies' blocks share the end label; a block ends where the next one starts
      ends += [source.find("label_PostLoopStore_End:", start), source.find("label_PostLoopStore_Copy", start + len(label))]
    path = source[start:min(e for e in ends if e >= 0)]
    pairs = 2 if "label_PostLoopStore_End_Odd%s:" % tag in path else 1
    assert "s_endpgm" not in path and path.count("branch to label_PersistentLoopClose") == pairs, (name, label)
    assert not re.search(r"s_barrier_(signal|wait) -3", path), (name, label)
    assert path.count("phantom tiles skip the TDM store") == (pairs if cluster and halfPlr else 0), (name, label)
  close = source.index("label_PersistentLoopClose:")
  assert "PostLoopStoreInNll: the TDM store is done with the staged tile" in source[close:close + 400], name


@pytest.mark.parametrize("config, index", [("plsin_gfx1250.yaml", 0), ("plsin_gfx1250.yaml", 10), ("plsin_streamk_gfx1250.yaml", 5)],
                         ids=["nll", "halfplr", "streamk_epilogue"])
def test_plsin_gfx1250_long_branches(monkeypatch, config, index):
  """A PLSIN path past the reach of s_cbranch: every plsin_ok branch to the ordinary path is a long branch (HalfPLR:
  the dispatch to the stubs)."""
  from tensilelite.Components.PostLoopStoreInNll import emit
  monkeypatch.setattr(emit, "_SHORT_BRANCH_MAX_INSTS", 0)  # the hosts read emit._SHORT_BRANCH_MAX_INSTS too
  kernels, results = _emit(config, index)
  for (name, source, error), kernel in zip(results, kernels):
    assert error == 0 and "label_Summation_End_PostLoopStore" in source, (name, error)
    # (the A / B rotate branch to the odd-wave copy spans one PLSIN path only and stays short)
    assert not re.search(r"s_cbranch_scc[01] label_PostLoopStore_End(_Opt)?\s", source), name
    if kernel["HalfPLR"]:
      # the loop exits cannot reach the blocks either: the dispatch at LoopEndL picks the block
      assert "PostLoopStore_Entry" not in source and "would run it?" in source, name
      continue
    lines = source.split("\n")
    after = [lines[i + 1] for i, line in enumerate(lines[:-1]) if line.startswith("s_cmp_eq_u32 s[sgprAlpha]")]
    # plsin_ok's alpha term: skip the s_setpc_b64 to the ordinary path when alpha == 1
    assert any(line.startswith("s_cbranch_scc1 label_NoBranch") for line in after), name
    assert "alpha != 1: the PLSIN store" not in source, name


def test_plsin_gfx1250_halfplr_block_per_loop_copy():
  """HalfPLR: every loop copy has a PLSIN block of its own, in loop copy order, each with its own store, so no
  register moves run in front of a shared block. Loop copy c - 1 leaves the loop straight to block c's entry (the last
  copy falls through to LoopEndL, block 0's), which sends a workgroup that ran every k step to the ordinary path: no
  dispatch."""
  kernels, results = _emit("plsin_gfx1250.yaml", 10)
  checked = 0
  for (name, source, error), kernel in zip(results, kernels):
    assert error == 0, (name, error)
    if not kernel["HalfPLR"]:
      continue
    assert "PostLoopStore_Stub" not in source, name
    copies = sorted(int(c) for c in re.findall(r"^label_PostLoopStore_Copy(\d+):", source, re.M))
    assert copies and copies == list(range(1, len(copies) + 1)), (name, copies)
    starts = [source.index("label_PostLoopStore_Shared:")] + [source.index("label_PostLoopStore_Copy%u:" % c) for c in copies]
    assert starts == sorted(starts), name
    for c in copies:
      assert "label_Summation_End_PostLoopStore_C%u:" % c in source, (name, c)
    exits = re.findall(r"^s_cbranch_scc1 (\w+)\s+// exit Loop", source, re.M)
    assert exits == ["label_PostLoopStore_Entry%u" % c for c in copies], (name, exits)
    assert "would run it?" not in source, name
    entries = [source.index("label_LoopEndL:")] + [source.index("label_PostLoopStore_Entry%u:" % c) for c in copies]
    for entry, start in zip(entries, starts):
      head = source[entry:start]
      assert entry < start and "s_cmp_eq_u32 s[sgprLoopCounterL], 0" in head and "label_PostLoopStore_End" in head, name
    checked += 1
  assert checked, "no HalfPLR kernel in the group"


def test_plsin_gfx1250_halfplr_gate_before_tensor_wait():
  """HalfPLR: plsin_ok and lastCopy are computed in the prologue in front of the first wait for the tensor loads (the
  wave idles there), with lastCopy = (k steps - 1) % 3 (three loop copies)."""
  kernels, results = _emit("plsin_gfx1250.yaml", 10)
  checked = 0
  for (name, source, error), kernel in zip(results, kernels):
    assert error == 0, (name, error)
    if not kernel["HalfPLR"]:
      continue
    lines = source.split("\n")
    gate = next(i for i, l in enumerate(lines) if "PostLoopStoreInNll: PLSIN unless a term fails" in l)
    loop = next(i for i, l in enumerate(lines) if l.startswith("label_LoopBeginL"))
    # (the drain when PGR = 2 but the loop runs once is not the window)
    waits = [i for i, l in enumerate(lines[:loop]) if l.startswith("s_wait_tensorcnt") and
             not lines[i - 1].startswith("label_skipPGR2_1")]
    assert waits and gate < waits[0], (name, gate, waits[:1])
    assert any("STATIC_DIV: divisor=3" in l for l in lines[gate:loop]), name
    checked += 1
  assert checked, "no HalfPLR kernel in the group"


@pytest.mark.parametrize("config, index", [("plsin_gfx1250.yaml", 9), ("plsin_streamk_gfx1250.yaml", 5)],
                         ids=["nll", "streamk"])
def test_plsin_gfx1250_epilogue_flag_in_prologue(config, index):
  """HalfPLR 0 with a run-time epilogue: its kernargs are loaded early in the prologue and folded into plsinNoEpilogue
  before the main loop (StreamK: in front of the persistent loop; otherwise in front of the first wait for the tensor
  loads); the NLL's plsin_ok reads the flag, with no kernarg load or wait of its own."""
  kernels, results = _emit(config, index)
  for (name, source, error), kernel in zip(results, kernels):
    assert error == 0, (name, error)
    lines = source.split("\n")
    flag = next(i for i, l in enumerate(lines) if "PostLoopStoreInNll: plsinNoEpilogue" in l)
    loop = next(i for i, l in enumerate(lines) if l.startswith("label_LoopBeginL"))
    if isPersistent(kernel):
      assert flag < next(i for i, l in enumerate(lines) if l.startswith("label_PersistentLoopStart")), name
    else:
      waits = [i for i, l in enumerate(lines[:loop]) if l.startswith("s_wait_tensorcnt") and
               not lines[i - 1].startswith("label_skipPGR2_1")]
      assert waits and lines.index(next(l for l in lines if "epilogue kernargs (issued by plsinEpilogueLoad)" in l)) < \
        waits[0], name
    after = "\n".join(lines[loop:])
    assert "issued by plsinEpilogueLoad" not in after and "epilogue kernargs in the user struct" not in after, name
    where = "front of the persistent loop" if isPersistent(kernel) else "the prologue"
    assert after.count("plsinNoEpilogue (set in %s)" % where) >= 1, name


@pytest.mark.parametrize("config, index", [("plsin_gfx1250.yaml", 9), ("plsin_gfx1250.yaml", 20),
                                           ("plsin_alpha_gfx1250.yaml", 4)], ids=["g10", "g22", "a5"])
def test_plsin_gfx1250_num_iter_zero_store_kernargs(config, index):
  """Store kernargs loaded once at the NLL start: the numIter == 0 jump in front of the main loop goes past that NLL
  start to PrefetchGlobalLastIterEnd (K = 0), so it loads the same kernargs in front of its long branch, and waits for
  them; a tile with k iterations branches over that copy."""
  _, results = _emit(config, index)
  loads = lambda block: [l.split("//")[0].strip() for l in block if l.startswith("s_load")]
  for name, source, error in results:
    assert error == 0, (name, error)
    lines = source.split("\n")
    waits = [i for i, l in enumerate(lines) if "PostLoopStoreInNll: store kernargs (numIter == 0)" in l]
    assert len(waits) == 1, (name, waits)
    jump = max(i for i in range(waits[0]) if "at last iteration?" in lines[i])
    assert lines[jump + 1].startswith("s_cbranch_scc0 label_NoBranch"), name
    assert lines[waits[0] + 1].startswith("s_getpc_b64"), name
    assert "branch to label_PrefetchGlobalLastIterEnd" in "\n".join(lines[waits[0]:waits[0] + 8]), name
    copy, after = loads(lines[jump:waits[0]]), loads(lines[waits[0]:])
    assert copy and any(after[i:i + len(copy)] == copy for i in range(len(after))), (name, copy)


def test_plsin_gfx1250_unknown_buffer_layout(monkeypatch):
  """Without the layout of the A / B buffers the last sub-iteration copy goes in front of the store prep, and the
  store follows it."""
  from tensilelite.Components.PostLoopStoreInNll import legacy
  known = {name: source for name, source, _ in _emit("plsin_gfx1250.yaml", 0)[1]}
  monkeypatch.setattr(legacy, "_deadVgprRanges", lambda writer, kernel, lastSubIter: None)
  kernels, results = _emit("plsin_gfx1250.yaml", 0)
  for (name, source, error), kernel in zip(results, kernels):
    assert error == 0 and "label_Summation_End_PostLoopStore" in source, (name, error)
    assert source != known[name], name  # the patch reached the host
    _checkPlsinStores(kernel, name, source)



# What StinkyTofu may add to or take from a keepOrder block without reordering it: waits / nops / VGPR MSB / prefetch,
# copies it propagates (v_mov), and the HalfPLR prefix WMMAs (with their local reads) it puts in front of the store
_ORDER_SKIP = re.compile(r"^(s_wait_|s_nop|v_nop|s_set_vgpr_msb|s_delay_alu|s_prefetch_inst|scheduling_fence|s_setreg_|"
                         r"v_mov_b32|v_wmma|ds_load)")


def _plsinPathOps(text):
  """The opcodes of every PLSIN path (label_Summation_End_PostLoopStore* up to its label_PostLoopStore_End*)."""
  lines, ops, inside = text.split("\n"), [], False
  for line in lines:
    code = line.split("//")[0].strip()
    if code.startswith("label_Summation_End_PostLoopStore") and code.endswith(":"):
      inside = True
    elif code.startswith("label_PostLoopStore_End") and code.endswith(":"):
      inside = False
    elif inside and code and not code.endswith(":") and not code.startswith((".", "/*")) \
        and not _ORDER_SKIP.match(code):
      ops.append(code.split()[0])
  return ops


_LAST_PLSIN_GROUP = max(index for config, index in _GROUPS if config == "plsin_gfx1250.yaml")  # G30: A / B rotate, HalfPLR 1 / 2


@pytest.mark.parametrize("index", [0, _LAST_PLSIN_GROUP])
def test_plsin_gfx1250_path_keeps_its_order(monkeypatch, index):
  """The PLSIN path is a keepOrder group: StinkyTofu's DAG scheduler leaves its stores and their VALU where the
  TensileLite order put them (plain and A / B rotate wave variants)."""
  import rocisa
  convert, texts = rocisa.toStinkyTofuModule, []

  def record(module, *args, **kwargs):
    texts.append(str(module))
    return convert(module, *args, **kwargs)

  monkeypatch.setattr(rocisa, "toStinkyTofuModule", record)
  kernels, results = _emit("plsin_gfx1250.yaml", index)
  assert len(texts) == len(results)
  for (name, source, error), text in zip(results, texts):
    before = _plsinPathOps(text)
    assert error == 0 and "ds_store_b" in " ".join(before), (name, error)
    assert _plsinPathOps(source) == before, name

def _firstInstruction(source, label):
  """The first instruction after `label:` (an s_wait_xcnt the XNACK rule puts in front of a prefetch aside)."""
  lines = source[source.index(label + ":"):].split("\n")[1:]
  return next(l.strip() for l in lines
              if l.strip() and not l.lstrip().startswith(("//", "/*", ".set", "s_wait_xcnt", "label_")))


@pytest.mark.parametrize("group, mode", [(9, 1), (10, 1), (10, -1)])
def test_plsin_gfx1250_post_loop_prefetch(tmp_path, group, mode):
  """PLSIN with SwInstructionPrefetch 1, or Auto (-1), which PLSIN resolves to Relative (no absolute s_prefetch_inst):
  post-loop prefetch (SwPrefetchPostLoop). The kernel-entry window stops at
  the main loop end (here under 32 KiB: fewer than 8 hints), and each path after the loop is a node fetched on its
  own: its head by path head prefetch, a decision tree in the prologue that prefetches the heads of the nodes the tile's path
  runs, the rest by a burst at its entry. The ordinary path (PostLoopStore_End) gets one or the other; with HalfPLR
  the blocks the direct loop exits reach get a path-head prefetch, behind a lastCopy test (the loop copy that runs
  the last k step picks the exit). Group 9 is HalfPLR 0, group 10 HalfPLR 1."""
  config = _DIR / "plsin_gfx1250.yaml"
  if mode != 1:
    text = config.read_text()
    assert "SwInstructionPrefetch: [1]" in text
    config = tmp_path / config.name
    config.write_text(text.replace("SwInstructionPrefetch: [1]", "SwInstructionPrefetch: [%d]" % mode))
  kernels, results = _emit(config, group)
  checked = 0
  for (name, source, error), kernel in zip(results, kernels):
    assert error == 0, (name, error)
    assert kernel["SwInstructionPrefetch"] == mode, name
    assert not re.search(r"^\s*s_prefetch_inst\s", source, re.M), name
    if not kernel["SwInstructionPrefetch"] or "label_PostLoopStore_End:" not in source:
      continue
    # the kernel-entry hints: the first run of prefetches in the kernel
    lines = source.split("\n")
    first = next(i for i, l in enumerate(lines) if l.startswith("s_prefetch_inst_pc_rel"))
    hints = next(i for i, l in enumerate(lines[first:]) if not l.startswith("s_prefetch_inst_pc_rel"))
    assert 1 <= hints < 8, (name, lines[first:first + 10])
    pathHead = lambda label: re.search(r"// path-head prefetch of [^\n]*\b%s\b" % label, source) is not None
    label = "label_PostLoopStore_End"
    assert pathHead(label) or _firstInstruction(source, label).startswith("s_prefetch_inst_pc_rel"), (name, label)
    if kernel["HalfPLR"]:
      for label in ["label_PostLoopStore_Entry%u" % c for c in (1, 2)]:
        assert pathHead(label), (name, label)
      assert "// path-head prefetch: lastCopy == 1\n" in source, name
    checked += 1
  assert checked, "no PLSIN kernel with SwInstructionPrefetch in the group"
