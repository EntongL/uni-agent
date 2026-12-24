import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isinf_layernorm_kernel(
    x_ptr,
    mask_ptr,
    out_ptr,
    eps,
    N,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    base = x_ptr + row * N + offs
    x = tl.load(base, mask=mask, other=0.0)

    # isinf mask (computed on the original values).
    # inf*0.0 -> NaN so (x*0.0 != x*0.0) is True; finite*0.0 -> 0.0 (False);
    # nan*0.0 -> NaN (True) but the (x == x) term excludes real NaN.
    x0 = x * 0.0
    isinf = (x0 != x0) & (x == x)
    tl.store(mask_ptr + row * N + offs, isinf, mask=mask)

    # layer norm over the row
    mean = tl.sum(x, 0) / N
    x_centered = tl.where(mask, x - mean, 0.0)
    var = tl.sum(x_centered * x_centered, 0) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    y = x_centered * rstd
    tl.store(out_ptr + row * N + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape, eps):
        super().__init__()
        self.normalized_shape = normalized_shape
        self.eps = eps

    def forward(self, x):
        x = x.contiguous()
        if x.dim() == 1:
            N = x.shape[0]
            x2 = x.reshape(1, N)
        else:
            N = x.shape[-1]
            x2 = x.view(-1, N)
        M = x2.shape[0]

        mask = torch.empty(x2.shape, dtype=torch.bool, device=x.device)
        out = torch.empty(x2.shape, dtype=x.dtype, device=x.device)

        BLOCK_SIZE = triton.next_power_of_2(N)
        _isinf_layernorm_kernel[(M,)](
            x2, mask, out, self.eps, N, BLOCK_SIZE=BLOCK_SIZE
        )

        mask = mask.view_as(x)
        out = out.view_as(x)
        return mask, out
