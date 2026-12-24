import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cumsum_softmax_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N
    offs = tl.arange(0, BLOCK_SIZE)
    valid_j = offs < N
    # load row as [BLOCK_SIZE], padded with 0
    v = tl.load(base + offs, mask=valid_j, other=0.0).to(tl.float32)
    # inclusive cumsum along the row via 2D triangular mask
    # i = output position (rows), j = input position (cols)
    i_idx = offs[:, None]      # [B,1]
    j_idx = offs[None, :]      # [1,B]
    tri = (j_idx <= i_idx) & valid_j[None, :]   # [B,B]
    vcol = v[None, :]          # [1,B]
    cs = tl.sum(tl.where(tri, vcol, 0.0), axis=1)  # [B]
    # softmax along row over valid positions, computed in fp32
    m = tl.max(tl.where(valid_j, cs, float('-inf')), 0)
    e = tl.exp(cs - m)
    e = tl.where(valid_j, e, 0.0)
    s = tl.sum(e, 0)
    res = e / s
    out_base = OUT + row * N
    tl.store(out_base + offs, res.to(OUT.dtype.element_ty), mask=valid_j)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        orig_shape = x.shape
        if x.dim() == 2:
            B, N = x.shape
        else:
            # flatten leading dims into batch, keep last dim as sequence
            N = x.shape[-1]
            x2 = x.reshape(-1, N)
            B = x2.shape[0]
        out = torch.empty_like(x2 if x.dim() != 2 else x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _cumsum_softmax_kernel[(B,)](x2 if x.dim() != 2 else x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        if x.dim() != 2:
            out = out.reshape(orig_shape)
        return out
