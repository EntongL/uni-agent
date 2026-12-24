import torch
import triton
import triton.language as tl


@triton.jit
def _subsort(X, col, x, N: tl.constexpr, S: tl.constexpr):
    o = tl.arange(0, S)
    a = tl.minimum(x, tl.load(X + (0 * S + o) * N + col))
    b = tl.minimum(x, tl.load(X + (1 * S + o) * N + col))
    x = tl.minimum(a, b)
    a = tl.minimum(x, tl.load(X + (2 * S + o) * N + col))
    b = tl.minimum(x, tl.load(X + (3 * S + o) * N + col))
    x = tl.minimum(a, b)
    a = tl.minimum(x, tl.load(X + (4 * S + o) * N + col))
    b = tl.minimum(x, tl.load(X + (5 * S + o) * N + col))
    x = tl.minimum(a, b)
    a = tl.minimum(x, tl.load(X + (6 * S + o) * N + col))
    b = tl.minimum(x, tl.load(X + (7 * S + o) * N + col))
    x = tl.minimum(a, b)
    return x


@triton.jit
def _sort_repeat_kernel(X, Out, N, R, S: tl.constexpr):
    col = tl.program_id(0)
    offs = tl.arange(0, S)
    for chunk in range(16):
        base = chunk * 128
        x = tl.minimum(
            _subsort(X, col, tl.load(X + (base + 0 * S + offs) * N + col), N, S),
            _subsort(X, col, tl.load(X + (base + 1 * S + offs) * N + col), N, S))
        x = tl.minimum(
            _subsort(X, col, tl.load(X + (base + 2 * S + offs) * N + col), N, S),
            _subsort(X, col, tl.load(X + (base + 3 * S + offs) * N + col), N, S))
        x = tl.minimum(
            _subsort(X, col, tl.load(X + (base + 4 * S + offs) * N + col), N, S),
            _subsort(X, col, tl.load(X + (base + 5 * S + offs) * N + col), N, S))
        x = tl.minimum(
            _subsort(X, col, tl.load(X + (base + 6 * S + offs) * N + col), N, S),
            _subsort(X, col, tl.load(X + (base + 7 * S + offs) * N + col), N, S))
        for rep in range(R):
            tl.store(Out + (base + offs) * R * N + rep * N + col, x)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_dimensions):
        super().__init__()
        self.repeat_interleave_dimensions = repeat_interleave_dimensions

    def forward(self, x):
        x = x.contiguous()
        N, W = x.shape
        R = self.repeat_interleave_dimensions
        out = torch.empty((N * R, W), device=x.device, dtype=x.dtype)
        _sort_repeat_kernel[(W,)](x, out, N, R, S=16)
        return out
