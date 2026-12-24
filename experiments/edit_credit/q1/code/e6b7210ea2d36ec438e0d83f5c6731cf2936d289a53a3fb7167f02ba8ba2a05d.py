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
        ndim = x.dim()
        if ndim == 0:
            y = torch.empty_like(x, dtype=self.dtype)
            y.copy_(x)
            y -= 1
            return y

        d = self.dim % ndim
        # Move the reduced dim to the last axis so each row is contiguous,
        # then flatten the leading dims into rows for a 1D inclusive scan.
        if d != ndim - 1:
            x = x.movedim(d, ndim - 1)
        orig_shape = x.shape
        last = orig_shape[-1]
        x2d = x.reshape(-1, last)
        y2d = torch.empty(x2d.shape, device=x.device, dtype=self.dtype)
        _cumsum_sub1_kernel[(x2d.shape[0],)](x2d, y2d, last, BLOCK_SIZE=128)
        out = y2d.reshape(orig_shape)
        if d != ndim - 1:
            out = out.movedim(ndim - 1, d)
        return out


def get_inputs():
    x = torch.tensor([1, 2, 3, 4], dtype=torch.float32)
    return [x]


def get_init_inputs():
    return [0, torch.float32]
