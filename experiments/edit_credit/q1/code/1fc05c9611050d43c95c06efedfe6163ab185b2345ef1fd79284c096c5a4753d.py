import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_normalize_kernel(x_ptr, w_ptr, out_ptr,
                            H, W,
                            BLOCK_SIZE: tl.constexpr):
    # one program per row (b, c); loop over H*W with fixed grid
    pid = tl.program_id(0)
    total = H * W
    base = pid * total
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < total

    x = tl.load(x_ptr + base + offs, mask=mask, other=0.0)
    w = tl.load(w_ptr)
    y = tl.where(x > 0, x, x * w)
    # accumulate the sum-of-squares in fp64 to match F.normalize reduction precision
    ss = tl.sum(y.to(tl.float64) * y.to(tl.float64), axis=0)
    inv = tl.math.rsqrt(ss + 1e-12).to(tl.float32)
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
            x, self.weight, out, H, W, BLOCK_SIZE=BLOCK_SIZE)
        return out
