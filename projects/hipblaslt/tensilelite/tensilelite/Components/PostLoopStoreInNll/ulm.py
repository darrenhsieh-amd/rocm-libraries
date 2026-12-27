# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""PostLoopStoreInNll L3 host for UseLoopModel: not implemented yet, so only its gate.

UseLoopModel generates its own NLL (the drains), so the legacy NLL split does not reach it. Its host will split the
last drain: the plan (plan.py) and the emitters (emit.py: plsinSplit with the drain region and its dead VGPR ranges)
are shared with the legacy hosts."""


def ulmPlsinRejectReason(state):
  """Why the PLSIN store is not implemented for a UseLoopModel kernel, or None."""
  return "UseLoopModel (its own NLL) is not implemented yet"
