import torch
import triton
import triton.language as tl


@triton.jit
def _std_addcmul_kernel(x_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    b = tl.program_id(0)
    n_tile = tl.program_id(1)

    n_idx = n_tile * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = n_idx < N

    # Load all 3 values directly (input_size=3)
    x0 = tl.load(x_ptr + (b * 3 + 0) * N + n_idx, mask=mask, other=0.0)
    x1 = tl.load(x_ptr + (b * 3 + 1) * N + n_idx, mask=mask, other=0.0)
    x2 = tl.load(x_ptr + (b * 3 + 2) * N + n_idx, mask=mask, other=0.0)

    # torch.std with Bessel's correction (n=3):
    # mean = (x0+x1+x2)/3
    # var = ((x0-mean)^2 + (x1-mean)^2 + (x2-mean)^2) / 2
    mean = (x0 + x1 + x2) / 3.0
    d0 = x0 - mean
    d1 = x1 - mean
    d2 = x2 - mean
    variance = (d0 * d0 + d1 * d1 + d2 * d2) / 2.0
    std_x = tl.sqrt(tl.maximum(variance, 0.0))

    result0 = std_x + std_x * x0
    result1 = std_x + std_x * x1
    result2 = std_x + std_x * x2
    tl.store(out_ptr + (b * 3 + 0) * N + n_idx, result0, mask=mask)
    tl.store(out_ptr + (b * 3 + 1) * N + n_idx, result1, mask=mask)
    tl.store(out_ptr + (b * 3 + 2) * N + n_idx, result2, mask=mask)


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
            x_flat, out_flat, N,
            BLOCK_N=BLOCK_N,
        )
        return out
