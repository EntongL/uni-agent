import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_pool_kernel(
    x_ptr, idx_ptr, out_ptr,
    C: tl.constexpr, H: tl.constexpr, W: tl.constexpr,
    N: tl.constexpr, H_OUT: tl.constexpr, W_OUT: tl.constexpr,
    H_IN: tl.constexpr, W_IN: tl.constexpr,
):
    bc = tl.program_id(0)          # b * C + c
    p = tl.program_id(1)           # n * H_OUT * W_OUT + ho * W_OUT + wo

    w_all = tl.arange(0, W)

    HW_C: tl.constexpr = H * W
    N_HW_C: tl.constexpr = N * H * W
    N_HW_OUT_C: tl.constexpr = N * H_OUT * W_OUT

    n = p // N_HW_OUT_C
    rem = p % N_HW_OUT_C
    ho = rem // W_OUT
    wo = rem % W_OUT

    xbase = x_ptr + bc * HW_C
    ibase = idx_ptr + bc * N_HW_C

    acc = tl.zeros((W,), dtype=x_ptr.dtype.element_ty)
    for j in tl.range(0, N):
        for ii in tl.range(0, H_IN):
            h = ho * H_IN + ii
            for wi in tl.range(0, W_IN):
                w = wo * W_IN + wi
                idx = tl.load(ibase + (j * H + h) * W + w)
                acc += tl.load(xbase + idx * W + w_all)

    s = tl.sum(acc) / (N * H_IN * W_IN)
    tl.store(out_ptr + p, s)


class ModelNew(nn.Module):
    def __init__(self, num_features, gather_dim, pool_output_size):
        super().__init__()
        self.num_features = num_features
        self.gather_dim = gather_dim
        self.pool = nn.AdaptiveAvgPool2d(pool_output_size)
        self.pool_output_size = pool_output_size

    def forward(self, x, indices):
        x = x.contiguous()
        indices = indices.contiguous()
        B, C, H, W = x.shape
        N = self.num_features
        H_OUT, W_OUT = self.pool_output_size
        H_IN = H // H_OUT
        W_IN = W // W_OUT

        dev = x.device
        out = torch.empty((B, C, N, W_OUT), device=dev, dtype=x.dtype)

        _gather_pool_kernel[(B * C, N * H_OUT * W_OUT)](
            x, indices, out,
            C, H, W,
            N, H_OUT, W_OUT,
            H_IN, W_IN,
        )
        return out
