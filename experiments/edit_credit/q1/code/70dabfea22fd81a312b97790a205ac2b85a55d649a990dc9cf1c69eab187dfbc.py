import torch
import triton
import triton.language as tl


@triton.jit
def _polar_any_reduce1(X, CF, M, N, BLOCK_IN: tl.constexpr):
    # x shape (M, N); any over dim 1 -> (M,); polar; CF interleaved float32 re,im
    row = tl.program_id(0)
    x_base = X + row * N
    acc = tl.zeros((BLOCK_IN,), dtype=tl.float32)
    for start in tl.range(0, N, BLOCK_IN):
        cols = start + tl.arange(0, BLOCK_IN)
        mask = cols < N
        vals = tl.load(x_base + cols, mask=mask, other=0.0)
        nz = (vals != 0.0).to(tl.float32)
        acc = tl.maximum(acc, nz)
    anyval = tl.max(acc, 0)  # scalar 0.0 or 1.0
    rho = anyval
    theta = anyval
    r = rho * tl.cos(theta)
    im = rho * tl.sin(theta)
    base = CF + 2 * row
    tl.store(base, r)
    tl.store(base + 1, im)


@triton.jit
def _polar_any_reduce0(X, CF, M, N, BLOCK_IN: tl.constexpr):
    # x shape (M, N); any over dim 0 -> (N,); polar; CF interleaved float32 re,im
    col = tl.program_id(0)
    acc = tl.zeros((BLOCK_IN,), dtype=tl.float32)
    for start in tl.range(0, M, BLOCK_IN):
        rows = start + tl.arange(0, BLOCK_IN)
        mask = rows < M
        vals = tl.load(X + rows * N + col, mask=mask, other=0.0)
        nz = (vals != 0.0).to(tl.float32)
        acc = tl.maximum(acc, nz)
    anyval = tl.max(acc, 0)
    rho = anyval
    theta = anyval
    r = rho * tl.cos(theta)
    im = rho * tl.sin(theta)
    base = CF + 2 * col
    tl.store(base, r)
    tl.store(base + 1, im)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, tensor_size):
        super().__init__()
        self.input_size = input_size
        self.tensor_size = tensor_size

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape[0], x.shape[1]
        if self.input_size == 1:
            out_len = M
            reduce_len = N
            kern = _polar_any_reduce1
        else:
            out_len = N
            reduce_len = M
            kern = _polar_any_reduce0
        cf = torch.empty((2 * out_len,), device=x.device, dtype=torch.float32)
        BLOCK_IN = triton.next_power_of_2(reduce_len)
        kern[(out_len,)](x, cf, M, N, BLOCK_IN=BLOCK_IN)
        return cf.view(torch.complex64)
