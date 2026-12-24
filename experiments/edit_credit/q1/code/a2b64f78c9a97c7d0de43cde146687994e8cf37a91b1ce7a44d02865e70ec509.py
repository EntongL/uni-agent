import torch
import triton
import triton.language as tl


@triton.jit
def _tile_max_kernel(X, Mb, numel, D1, D2, D3, B: tl.constexpr):
    # Reads B consecutive x elems (int32, contiguous, coreDim-safe) and folds
    # the dim1 reduction across programs via tl.atomic_max into Mb[d1, c, r].
    pid = tl.program_id(0)
    base = pid * B
    offs = base + tl.arange(0, B)
    x = tl.load(X + offs)

    r = offs % D3
    q = offs // D3
    c = q % D2
    q2 = q // D2
    d1 = q2 % D1

    idx = (d1 * D2 + c) * D3 + r
    tl.atomic_max(Mb + idx, x)


@triton.jit
def _log2_kernel(Mb, Out, D2, D3, B: tl.constexpr):
    # Mb[d1, c, r] -> Out[n, 0, c, r] (contiguous, int32) via log2.
    pid = tl.program_id(0)
    offs = pid * B + tl.arange(0, B)
    m = tl.load(Mb + offs)
    r = offs % D3
    q = offs // D3
    c = q % D2
    n = q // D2
    row = (n * D2 + c) * D3 + r
    tl.store(Out + row, tl.log2(m))


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        D0, D1, D2, D3 = x.shape
        numel = D0 * D1 * D2 * D3
        M = D1 * D2 * D3
        dev = x.device
        out = torch.empty((D0, 1, D2, D3), device=dev, dtype=x.dtype)
        Mb = torch.empty((M,), device=dev, dtype=x.dtype)
        Mb.fill_(-3.4028234663852886e38)  # -inf for float32

        B = 4096
        assert numel % B == 0 and B % D1 == 0
        _tile_max_kernel[(numel // B,)](x, Mb, numel, D1, D2, D3, B=B)
        _log2_kernel[(M // 1024,)](Mb, out, D2, D3, B=1024)
        return out
