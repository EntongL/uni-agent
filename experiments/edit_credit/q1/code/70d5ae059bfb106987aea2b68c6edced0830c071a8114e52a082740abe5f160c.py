import math

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _convT_scatter(xp, wt, accp, OH, OW,
                   HIN, WIN, Cin, Cout,
                   kh, kw, sh, sw, ph, pw,
                   CIN: tl.constexpr, COUT: tl.constexpr,
                   HINc: tl.constexpr, WINc: tl.constexpr):
    n = tl.program_id(0)
    hblock = tl.program_id(1)
    wblock = tl.program_id(2)
    HWB = tl.num_programs(2)

    # this program owns the fixed wout column wj = hblock*HWB + pid2
    wj = hblock * HWB + tl.program_id(2)
    hblock_start = tl.program_id(1) * 0  # h handled below via hi loop

    for hi in tl.range(0, HIN):
        # hi = source height cell
        for wj0 in tl.range(0, WIN, 1):
            pass
