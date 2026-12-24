import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sdpa_diag_kernel(x_ptr, out_ptr, scaling_factor, L,
                       BLOCK_L: tl.constexpr):
    b = tl.program_id(0)
    base = x_ptr + b * L

    # Sum over all i of x[b, i]
    offs = tl.arange(0, BLOCK_L)
    mask = offs < L
    vals = tl.load(base + offs, mask=mask, other=0.0)
    total = tl.sum(vals)

    # out[b, j] = total * scaling_factor / L for every j
    out_base = out_ptr + b * L
    tl.store(out_base + offs, total * scaling_factor / L, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, attention_head_size, scaling_factor):
        super().__init__()
        self.attention_head_size = attention_head_size
        self.scaling_factor = scaling_factor

    def forward(self, x):
        B, L = x.shape
        out = torch.empty_like(x)
        BLOCK_L = max(16, triton.next_power_of_2(L))
        _sdpa_diag_kernel[(B,)](
            x, out, self.scaling_factor, L,
            BLOCK_L=BLOCK_L,
        )
        return out
