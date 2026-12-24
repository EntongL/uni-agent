import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_normalize_kernel(x_ptr, w_ptr, out_ptr,
                            C, H, W,
                            BLOCK_SIZE: tl.constexpr):
    # one program per row (b, c); loop over H*W with fixed grid
    pid = tl.program_id(0)
    total = H * W
    base = pid * total
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < total

    x = tl.load(x_ptr + base + offs, mask=mask, other=0.0)
    w = tl.load(w_ptr, mask=mask, other=0.0)
    y = tl.where(x > 0, x, x * w)
    ss = tl.sum(y * y, axis=0)
    inv = tl.rsqrt(ss + 1e-12)
    out = y * inv
    tl.store(out_ptr + base + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.num_parameters = num_parameters
        self.init = init
        self.weight = nn.Parameter(torch.full((num_parameters,), float(init), dtype=torch.float32))

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        out = torch.empty_like(x)
        n_rows = B * C
        BLOCK_SIZE = triton.next_power_of_2(H * W)
        _prelu_normalize_kernel[(n_rows,)](
            x, self.weight, out, C, H, W, BLOCK_SIZE=BLOCK_SIZE)
        return out
