import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_glu_kernel(x_ptr, out_ptr, N_HALF: tl.constexpr):
    # each program handles one row (batch element)
    row = tl.program_id(0)
    cols = tl.arange(0, N_HALF)
    # x shape: (batch, 2*N_HALF); first half is a, second half is b
    a = tl.load(x_ptr + row * (2 * N_HALF) + cols)
    b = tl.load(x_ptr + row * (2 * N_HALF) + N_HALF + cols)
    silu_a = a * tl.sigmoid(a)
    result = silu_a * b
    tl.store(out_ptr + row * N_HALF + cols, result)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        batch = x.shape[0]
        n_half = self.in_features // 2
        out = torch.empty((batch, n_half), device=x.device, dtype=x.dtype)
        _silu_glu_kernel[(batch,)](x, out, N_HALF=n_half)
        return out
