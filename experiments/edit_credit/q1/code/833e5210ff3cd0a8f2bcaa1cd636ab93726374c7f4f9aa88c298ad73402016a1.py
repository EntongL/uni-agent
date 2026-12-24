import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_glu_kernel(X, Out, N, BLOCK: tl.constexpr):
    # x shape: (batch, 2*N)
    # Step 1: silu elementwise: s = x * sigmoid(x), shape (batch, 2*N)
    # Step 2: GLU(dim=1): out = s[:, :N] * sigmoid(s[:, N:]), shape (batch, N)
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    base = pid * (2 * N)
    x1 = tl.load(X + base + offs, mask=mask, other=0.0)
    x2 = tl.load(X + base + N + offs, mask=mask, other=0.0)
    # silu
    s1 = x1 * tl.sigmoid(x1)
    s2 = x2 * tl.sigmoid(x2)
    # GLU: first_half * sigmoid(second_half)
    result = s1 * tl.sigmoid(s2)
    tl.store(Out + pid * N + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.half = in_features // 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty((x.shape[0], self.half), device=x.device, dtype=x.dtype)
        N = self.half
        BLOCK = triton.next_power_of_2(N)
        grid = (x.shape[0],)
        _silu_glu_kernel[grid](x, out, N, BLOCK=BLOCK)
        return out
