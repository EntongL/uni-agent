import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_pool_kernel(
    x_ptr, idx_ptr, out_ptr,
    B, C, H, W,
    N,
    H_IN, W_IN,
):
    b = tl.program_id(0)
    c = tl.program_id(1)
    j = tl.program_id(2)
    wo = tl.program_id(3)

    xbase = x_ptr + (b * C + c) * (H * W)
    wcol = wo * W_IN
    ibase = idx_ptr + (b * C + c) * (N * W) + (j * W + wcol)

    acc = tl.zeros((H_IN, W_IN), dtype=x_ptr.dtype.element_ty)
    for i in tl.range(H_IN):
        row = tl.arange(0, W_IN)
        idx = tl.load(ibase + i * W + row)
        val = tl.load(xbase + idx * W + wcol + row)
        acc += val[None, :]

    s = tl.sum(acc) / (H_IN * W_IN)
    obase = out_ptr + (b * C + c) * (N * W_IN)
    tl.store(obase + j * W_IN + wo, s)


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
        out = torch.empty((B, C, N, W_IN), device=dev, dtype=x.dtype)

        _gather_pool_kernel[(B, C, N, W_OUT)](
            x, indices, out,
            B, C, H, W, N,
            H_IN, W_IN,
        )
        return out
