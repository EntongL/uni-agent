import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---- kernel 1: for each (b,h,w) column of 3 values, build a float that encodes
# (value, index) and sort it ascending via tl.sort; write the 3 packed floats. ----
@triton.jit
def _build_sorted_kernel(x_ptr, sorted_ptr,
                         B, H, W, D,
                         NUM_PROGS: tl.constexpr,
                         K: tl.constexpr):
    pid = tl.program_id(0)
    col = pid * K  # linear index over B*H*W columns
    b = col // (H * W)
    rem = col % (H * W)
    h = rem // W
    w = rem % W

    idx = tl.arange(0, K)
    # load 3 feature values for this (b,h,w)
    vals = tl.load(x_ptr + ((b * D + idx) * H * W + h * W + w))
    # pack value (upper bits) + index (lower bits) so ascending order == (value,index)
    packed = vals.to(tl.float32) * 1048576.0 + idx.to(tl.float32)
    s = tl.sort(packed, dim=0, descending=False)
    tl.store(sorted_ptr + col * K + idx, s)


# ---- kernel 2: rank each original element within its column; that rank ==
# the stable-argsort position == flattened output index.  Loop over columns
# in fixed-size blocks using tl.num_programs(0). ----
@triton.jit
def _rank_kernel(x_ptr, sorted_ptr, out_ptr,
                 B, H, W, D,
                 NUM_PROGS: tl.constexpr,
                 BLOCK: tl.constexpr,
                 K: tl.constexpr):
    total = B * H * W
    bidx = tl.arange(0, BLOCK)
    for base in tl.range(0, total, NUM_PROGS * BLOCK):
        base_idx = base + bidx  # [BLOCK] column ids
        mask = base_idx < total
        b = base_idx // (H * W)
        rem = base_idx % (H * W)
        h = rem // W
        w = rem % W

        idx = tl.arange(0, K)
        vals = tl.load(x_ptr + ((b[:, None] * D + idx[None, :]) * H * W
                                + h[:, None] * W + w[:, None]),
                       mask=mask[:, None], other=float('inf'))
        packed = vals.to(tl.float32) * 1048576.0 + idx[None, :].to(tl.float32)  # [BLOCK,K]

        s = tl.load(sorted_ptr + base_idx[:, None] * K + idx[None, :],
                    mask=mask[:, None], other=0.0)  # [BLOCK,K]

        # stable ascending rank of each packed value within its row
        less = (s[None, :, :] < packed[:, :, None]).to(tl.int32)
        tie = (s[None, :, :] == packed[:, :, None]).to(tl.int32)
        cum_less = tl.cumsum(less, 1)
        cum_tie = tl.cumsum(tie, 1)
        rank = cum_less - tl.minimum(cum_tie, 1)  # [BLOCK,K]

        tl.store(out_ptr + base_idx * K + idx, rank, mask=mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        B, D, H, W = x.shape
        K = D
        x = x.contiguous()
        device = x.device

        total = B * H * W
        sorted_t = torch.empty((total, K), device=device, dtype=torch.float32)
        out = torch.empty((B * D * H * W,), device=device, dtype=torch.int64)

        _build_sorted_kernel[(total,)](x, sorted_t, B, H, W, D,
                                       total, K, num_warps=1)

        NUM_PROGS = min(total, 256)
        BLOCK = triton.cdiv(total, NUM_PROGS)
        _rank_kernel[(NUM_PROGS,)](x, sorted_t, out, B, H, W, D,
                                   NUM_PROGS, BLOCK, K, num_warps=1)

        return out
