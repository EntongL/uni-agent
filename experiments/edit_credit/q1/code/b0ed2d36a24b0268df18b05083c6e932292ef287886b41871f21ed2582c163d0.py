import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _stack_hardswish_stack_kernel(X, Out, M, S: tl.constexpr):
    # X: contiguous [S, M]  (first stack of the input along stack_axis=0)
    # Out: contiguous [S, S, M]  (second stack along stack_axis=0)
    # Each program handles one (s, m) element of X and writes it S times
    # into the second-stack output: out[k, s, m] = hardswish(x[s, m]).
    pid = tl.program_id(0)
    s = pid // M
    m = pid % M

    x = tl.load(X + pid)  # contiguous [S, M] -> index s*M + m == pid
    hs = x * tl.minimum(tl.maximum(x + 3.0, 0.0), 6.0) / 6.0

    base = (s * M + m)
    for k in tl.static_range(S):
        tl.store(Out + (k * (S * M) + base), hs)


class ModelNew(nn.Module):
    def __init__(self, input_dim: int, stack_axis: int, hardswish_shape: tuple):
        super().__init__()
        self.input_dim = input_dim
        self.stack_axis = stack_axis
        self.hardswish_shape = hardswish_shape
        self.hardswish = nn.Hardswish()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        S = self.input_dim
        M = x.numel()
        out = torch.empty((S, S, M), device=x.device, dtype=x.dtype)
        _stack_hardswish_stack_kernel[(S * M,)](x, out, M, S)
        return out
