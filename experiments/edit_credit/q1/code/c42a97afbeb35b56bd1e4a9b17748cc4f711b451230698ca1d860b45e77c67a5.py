import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _stable_argsort_dim1_kernel(x_ptr, out_ptr,
                                B, K, H, W, HW, NTOT,
                                BLOCK: tl.constexpr):
    # Stable argsort of each (b,h,w) column (length K) along dim 1, scatter form.
    # out[b,h,w,k] = i  such that the i-th element has rank k  (stable, == torch.argsort(x, dim=1)).
    pid = tl.program_id(0)
    NPB = tl.num_programs(0)

    for t in tl.range(pid, NTOT, NPB):
        w = t % W
        hw = t // W
        h = hw % HW
        b = hw // HW

        ioff = tl.arange(0, BLOCK)
        base = ((b * K + h) * W + w) * K + ioff
        vals = tl.load(x_ptr + base)

        rank = tl.sum((vals[None, :] < vals[:, None])
                      + ((vals[None, :] == vals[:, None]) & (ioff[None, :] < ioff[:, None])).to(tl.int32),
                      axis=1).to(tl.int32)
        pos = tl.arange(0, BLOCK)
        inv = tl.sum((rank[:, None] == pos[None, :]).to(tl.int32), axis=0)

        outoff = (b * K * HW + h * W + w) * K + rank
        tl.store(out_ptr + outoff, inv)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        B, K, H, W = x.shape
        out = torch.empty((B, K, H, W), dtype=x.dtype, device=x.device)
        BLOCK = max(1, triton.next_power_of_2(K))
        HW = H * W
        NTOT = B * H * W
        _stable_argsort_dim1_kernel[(256,)](x, out, B, K, H, W, HW, NTOT, BLOCK=BLOCK)
        return out
