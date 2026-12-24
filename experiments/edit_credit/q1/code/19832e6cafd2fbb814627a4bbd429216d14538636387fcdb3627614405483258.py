import torch
import triton
import triton.language as tl


@triton.jit
def _clamp_min_sum_kernel(x_ptr, out_ptr, clamp_min_value, M, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(x_ptr + row * N + offs, mask=mask, other=0.0)
    x = tl.maximum(x, clamp_min_value)
    result = tl.sum(x, axis=0)
    tl.store(out_ptr + row, result)


class ModelNew(torch.nn.Module):
    def __init__(self, clamp_min_value, sum_dims):
        super().__init__()
        self.clamp_min_value = clamp_min_value
        self.sum_dims = sum_dims

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M,), dtype=x.dtype, device=x.device)
        BLOCK_N = triton.next_power_of_2(N)
        _clamp_min_sum_kernel[(M,)](
            x, out, self.clamp_min_value, M, N, BLOCK_N=BLOCK_N
        )
        return out
