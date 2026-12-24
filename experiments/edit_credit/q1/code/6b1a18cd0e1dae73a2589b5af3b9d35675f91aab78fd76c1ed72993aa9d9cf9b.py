import torch
import triton
import triton.language as tl


@triton.jit
def _stack_expm1_kernel(x_ptr, y_ptr, N, D, BLOCK_D: tl.constexpr):
    # out[i, j, d] = expm1(x[i, d])  for the reference torch.stack([expm1(xi) for xi in x])
    i = tl.program_id(0)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    vals = tl.load(x_ptr + i * D + offs, mask=mask)
    ev = tl.exp(vals) - 1.0
    for j in range(N):
        tl.store(y_ptr + (i * N + j) * D + offs, ev, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        D = int(x.shape[-1])
        r = x.reshape(-1, D)
        N, D = r.shape
        y = torch.empty((N, N, D), device=x.device, dtype=x.dtype)
        BLOCK_D = triton.next_power_of_2(max(D, 1))
        _stack_expm1_kernel[(N,)](r, y, N, D, BLOCK_D=BLOCK_D)
        return y
