import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argsort_1d_kernel(x_ptr, out_ptr, K,
                       BLOCK_SIZE: tl.constexpr):
    # x_ptr -> [K] float32 values along the sort axis (one row per program)
    # out_ptr -> [K] stable ascending argsort (matches torch.argsort stable=True)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < K
    x = tl.load(x_ptr + offs, mask=mask, other=float("inf"))
    xb = x.to(tl.int32, bitcast=True)
    sign_bit = (xb & (1 << 31)).to(tl.float64) * 2.0
    # monotone increasing float32 bit pattern (works for + and - values)
    bitpat = sign_bit + (xb & 0x7FFFFFFF).to(tl.float64)
    key = bitpat + offs.to(tl.float64) * 1e-30

    # cnt_i[e] = # of strictly-smaller keys among elements with index < e
    #   = sum_{j<e} 1[key[j] < key[e]]   (stable => j<e)
    lt = (key[:, None] < key[None, :]).to(tl.int32)
    cnt_i = tl.cumsum(lt, 1) - lt

    r32 = tl.arange(0, BLOCK_SIZE).to(tl.int32)
    for r in tl.range(0, K):
        m = (cnt_i == r) & (key >= r.to(tl.float64) * 1e-30)
        j = tl.sum(tl.where(m, r32, 0), 0)
        tl.store(out_ptr + r, j)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        orig_shape = x.shape
        nd = x.dim()
        D = self.dim % nd
        x = x.transpose(D, 0)          # sort axis to front
        K = x.shape[0]
        n_out = x.numel() // K
        out = torch.empty_like(x, dtype=torch.int64)

        if K > 0:
            BLOCK_SIZE = triton.next_power_of_2(K)
            _argsort_1d_kernel[(n_out,)](x, out, K, BLOCK_SIZE=BLOCK_SIZE)

        out = out.contiguous()
        x_t = out.transpose(0, D)
        return x_t.view(orig_shape[0], -1)


def get_inputs():
    x = torch.randn(16, 3, 256, 256)
    return [x]


def get_init_inputs():
    return [1]
