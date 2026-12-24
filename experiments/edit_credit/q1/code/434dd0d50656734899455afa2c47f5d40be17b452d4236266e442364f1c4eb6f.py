import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_glu_kernel(X, Out, N, BLOCK: tl.constexpr):
    # x shape: (batch, in_features) where in_features = 2 * N
    # silu applied elementwise, then GLU(dim=1) splits last dim in half
    # result: out[b, i] = silu(x[b, i]) * x[b, i + N]
    pid = tl.program_id(0)
    # each program handles one batch row
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    # load first half (for silu) and second half (gate)
    x1 = tl.load(X + pid * (2 * N) + offs, mask=mask, other=0.0)
    x2 = tl.load(X + pid * (2 * N) + N + offs, mask=mask, other=0.0)
    # silu(x) = x * sigmoid(x) = x / (1 + exp(-x))
    silu_x1 = x1 * tl.sigmoid(x1)
    result = silu_x1 * x2
    tl.store(Out + pid * N + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.half = in_features // 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty((x.shape[0], self.half), device=x.device, dtype=x.dtype)
        N = self.half
        # choose block size >= N
        BLOCK = triton.next_power_of_2(N)
        grid = (x.shape[0],)
        _silu_glu_kernel[grid](x, out, N, BLOCK=BLOCK)
        return out
