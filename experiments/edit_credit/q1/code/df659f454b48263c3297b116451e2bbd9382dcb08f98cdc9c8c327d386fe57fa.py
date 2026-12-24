import torch
import triton
import triton.language as tl


@triton.jit
def _polar_any_reduce1(X, OUT, M, N, BLOCK_IN: tl.constexpr):
    # x shape (M, N); any over dim 1 -> (M,); polar -> complex64 stored directly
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
    cv = r + im * 1j
    tl.store(OUT + row, cv)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, tensor_size):
        super().__init__()
        self.input_size = input_size
        self.tensor_size = tensor_size

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape[0], x.shape[1]
        out = torch.empty((M,), device=x.device, dtype=torch.complex64)
        BLOCK_IN = triton.next_power_of_2(N)
        _polar_any_reduce1[(M,)](x, out, M, N, BLOCK_IN=BLOCK_IN)
        return out
