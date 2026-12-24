import torch
import triton
import triton.language as tl


@triton.jit
def _subsort(x, o0, o1, o2, o3, o4, o5, o6, o7, N: tl.constexpr, S: tl.constexpr):
    a = tl.minimum(x, tl.load(X + (o0 + tl.arange(0, S)) * N + col))
    b = tl.minimum(x, tl.load(X + (o1 + tl.arange(0, S)) * N + col))
    x = tl.minimum(a, b)
    a = tl.minimum(x, tl.load(X + (o2 + tl.arange(0, S)) * N + col))
    b = tl.minimum(x, tl.load(X + (o3 + tl.arange(0, S)) * N + col))
    x = tl.minimum(a, b)
    a = tl.minimum(x, tl.load(X + (o4 + tl.arange(0, S)) * N + col))
    b = tl.minimum(x, tl.load(X + (o5 + tl.arange(0, S)) * N + col))
    x = tl.minimum(a, b)
    a = tl.minimum(x, tl.load(X + (o6 + tl.arange(0, S)) * N + col))
    b = tl.minimum(x, tl.load(X + (o7 + tl.arange(0, S)) * N + col))
    x = tl.minimum(a, b)
    return x


@triton.jit
def _sort_repeat_kernel(X, Out, N, R, S: tl.constexpr):
    col = tl.program_id(0)
    offs = tl.arange(0, S)
    for chunk in range(16):
        base = chunk * 128
        x = tl.minimum(
            _subsort(tl.load(X + (base + 0 * S + offs) * N + col), 0, S, 2 * S, 3 * S, 4 * S, 5 * S, 6 * S, 7 * S, N, S),
            _subsort(tl.load(X + (base + 1 * S + offs) * N + col), 0, S, 2 * S, 3 * S, 4 * S, 5 * S, 6 * S, 7 * S, N, S))
        x = tl.minimum(
            _subsort(tl.load(X + (base + 2 * S + offs) * N + col), 0, S, 2 * S, 3 * S, 4 * S, 5 * S, 6 * S, 7 * S, N, S),
            _subsort(tl.load(X + (base + 3 * S + offs) * N + col), 0, S, 2 * S, 3 * S, 4 * S, 5 * S, 6 * S, 7 * S, N, S))
        x = tl.minimum(
            _subsort(tl.load(X + (base + 4 * S + offs) * N + col), 0, S, 2 * S, 3 * S, 4 * S, 5 * S, 6 * S, 7 * S, N, S),
            _subsort(tl.load(X + (base + 5 * S + offs) * N + col), 0, S, 2 * S, 3 * S, 4 * S, 5 * S, 6 * S, 7 * S, N, S))
        x = tl.minimum(
            _subsort(tl.load(X + (base + 6 * S + offs) * N + col), 0, S, 2 * S, 3 * S, 4 * S, 5 * S, 6 * S, 7 * S, N, S),
            _subsort(tl.load(X + (base + 7 * S + offs) * N + col), 0, S, 2 * S, 3 * S, 4 * S, 5 * S, 6 * S, 7 * S, N, S))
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
