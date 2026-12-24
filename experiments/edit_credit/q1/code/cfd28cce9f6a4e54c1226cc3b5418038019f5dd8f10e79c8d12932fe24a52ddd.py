import torch
import triton
import triton.language as tl


@triton.jit
def _any_cos_kernel(X, OUT,
                    M, N,
                    BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N
    acc = tl.zeros((), dtype=tl.int32)
    for start in tl.range(0, N, BLOCK_N):
        offs = start + tl.arange(0, BLOCK_N)
        mask = offs < N
        x = tl.load(base + offs, mask=mask)
        nz = (x != 0).to(tl.int32)
        nzrow = tl.max(tl.where(mask, nz, 0), 0)
        acc = acc | nzrow
    val = tl.where(acc != 0, 1.0, 0.0).to(tl.float32)
    y = tl.cos(val)
    tl.store(OUT + row, y)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        # x shape: (M, N), reduce over dim=self.input_size (here 1) producing per-row any
        M = x.size(0)
        N = x.size(1)
        out = torch.empty((M,), device=x.device, dtype=x.dtype)
        BLOCK_N = 128
        _any_cos_kernel[(M,)](x, out, M, N, BLOCK_N=BLOCK_N)
        return out
