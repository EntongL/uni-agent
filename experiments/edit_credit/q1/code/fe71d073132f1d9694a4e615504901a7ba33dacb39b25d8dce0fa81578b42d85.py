import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cumprod_dim0_kernel(Xp, Op, M, N, BLOCK_M: tl.constexpr):
    # one program per column j
    j = tl.program_id(0)
    acc = 1.0
    base = Xp + j  # column j start; X is contiguous (M, N), element (i, j) at i*N + j
    out_base = Op + j
    for i0 in tl.range(0, M, BLOCK_M):
        # load a tile of rows [i0, i0+BLOCK_M) for this single column j
        i_off = i0 + tl.arange(0, BLOCK_M)
        mask = i_off < M
        # element address: i*N + j
        vals = tl.load(Xp + i_off * N + j, mask=mask, other=1.0)
        # need sequential cumprod within this tile of a 1-D column slice.
        # We only have one element per row here (single column), so cumprod over
        # rows is just a running product. tl.cumprod operates along an axis of a
        # tensor; here our "tile" is a 1-D vector of BLOCK_M values down the rows.
        # Running product of vals with carry-in acc:
        cp = tl.cumprod(vals, 0)
        # incorporate carry-in: each output = acc_running * (product of prior in-tile)
        # cumprod(vals)[k] = vals[0]*...*vals[k]; we want acc * vals[0]*...*vals[k]
        res = acc * cp
        tl.store(Op + i_off * N + j, res, mask=mask)
        # update acc to full product through end of this tile
        # last valid element's running product = product of all valid vals in tile
        # cp at the last valid index equals prod of vals[0..last_valid].
        # Since masked lanes hold other=1.0, cumprod over full BLOCK_M with 1.0 padding
        # at the tail equals prod of valid prefix. Take the max index value.
        # Easiest: total = tl.prod(vals, 0) but that includes padded 1.0 -> fine.
        acc = acc * tl.prod(vals, 0)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        # reference is cumprod along dim=0 on a 2-D tensor (M, N)
        M = shape[0]
        N = shape[1]
        out = torch.empty_like(x)
        BLOCK_M = triton.next_power_of_2(max(1, M))
        _cumprod_dim0_kernel[(N,)](x, out, M, N, BLOCK_M=BLOCK_M)
        return out
