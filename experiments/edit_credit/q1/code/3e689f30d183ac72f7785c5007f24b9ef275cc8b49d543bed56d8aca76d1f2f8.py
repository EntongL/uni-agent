import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_sub1_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    for start in tl.range(0, N, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        x = tl.load(X + base + offs, mask=mask, other=0.0)
        c = tl.cumsum(x, axis=0) - 1.0
        tl.store(Y + base + offs, c, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, dtype):
        super().__init__()
        self.dim = dim
        self.dtype = dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        ndim = x.dim()
        if ndim == 0:
            y = torch.empty_like(x, dtype=self.dtype)
            y.copy_(x)
            y -= 1
            return y

        d = self.dim % ndim
        # Move the reduced dim to the last axis, then flatten the leading
        # dims into rows so each program handles one reduced row (1D scan).
        if d != ndim - 1:
            x = torch.movedim(x, d, ndim - 1)
            x = x.contiguous()
        last = x.shape[-1]
        rows = x.numel() // last
        x2d = x.view(rows, last)
        y2d = torch.empty_like(x2d, dtype=self.dtype)
        _cumsum_sub1_kernel[(rows,)](x2d, y2d, last, BLOCK_SIZE=128)
        out = y2d.view(x.shape)
        if d != ndim - 1:
            out = torch.movedim(out, ndim - 1, d)
        return out


def get_inputs():
    x = torch.tensor([1, 2, 3, 4], dtype=torch.float32)
    return [x]


def get_init_inputs():
    return [0, torch.float32]
