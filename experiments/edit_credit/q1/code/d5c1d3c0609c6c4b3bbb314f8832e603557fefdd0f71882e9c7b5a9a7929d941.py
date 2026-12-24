import torch
import triton
import triton.language as tl


@triton.jit
def _std_addcmul_kernel(x_ptr, out_ptr, input_size, N, BLOCK_N: tl.constexpr):
    b = tl.program_id(0)
    n_tile = tl.program_id(1)

    n_idx = n_tile * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = n_idx < N

    total = tl.zeros((BLOCK_N,), dtype=tl.float32)
    total_sq = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for r in range(0, input_size):
        vals = tl.load(x_ptr + (b * input_size + r) * N + n_idx, mask=mask, other=0.0)
        total += vals
        total_sq += vals * vals

    # torch.std uses Bessel's correction: var = (sum_sq - n*mean^2) / (n-1)
    n = input_size
    mean = total / n
    variance = (total_sq - n * mean * mean) / (n - 1)
    std_x = tl.sqrt(tl.maximum(variance, 0.0))

    for r in range(0, input_size):
        vals = tl.load(x_ptr + (b * input_size + r) * N + n_idx, mask=mask, other=0.0)
        result = std_x + std_x * vals
        tl.store(out_ptr + (b * input_size + r) * N + n_idx, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_size):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.reduction_size = reduction_size

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        batch_size = x.shape[0]
        N = x.shape[2] * x.shape[3]
        x_flat = x.view(batch_size, self.input_size, N)
        out_flat = out.view(batch_size, self.input_size, N)

        BLOCK_N = 1024
        grid = (batch_size, triton.cdiv(N, BLOCK_N))
        _std_addcmul_kernel[grid](
            x_flat, out_flat, self.input_size, N,
            BLOCK_N=BLOCK_N,
        )
        return out
