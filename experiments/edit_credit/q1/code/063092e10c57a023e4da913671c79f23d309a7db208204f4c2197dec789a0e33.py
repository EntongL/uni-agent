import torch
import triton
import triton.language as tl


@triton.jit
def _digamma_f32(x):
    # Digamma via asymptotic expansion with shift for convergence
    n_shift = 8
    y = x + n_shift
    result = tl.log(y) - 0.5 / y
    y2 = y * y
    result = result - (1.0 / 6.0) / (2.0 * y2)
    result = result + (1.0 / 30.0) / (4.0 * y2 * y2)
    result = result - (1.0 / 42.0) / (6.0 * y2 * y2 * y2)
    result = result + (1.0 / 30.0) / (8.0 * y2 * y2 * y2 * y2)
    result = result - 1.0 / (x + 0.0)
    result = result - 1.0 / (x + 1.0)
    result = result - 1.0 / (x + 2.0)
    result = result - 1.0 / (x + 3.0)
    result = result - 1.0 / (x + 4.0)
    result = result - 1.0 / (x + 5.0)
    result = result - 1.0 / (x + 6.0)
    result = result - 1.0 / (x + 7.0)
    return result


@triton.jit
def digamma_cumsum_kernel(
    x_ptr, out_ptr, n, BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n
    # Both x_ptr and out_ptr are float32
    x = tl.load(x_ptr + offs, mask=mask, other=1.0)
    d = _digamma_f32(x)
    # Inclusive prefix sum via 2D triangular mask
    row = tl.arange(0, BLOCK_SIZE)[:, None]
    col = tl.arange(0, BLOCK_SIZE)[None, :]
    tri_mask = (col <= row) & (col < n)
    d_2d = tl.broadcast_to(d[None, :], (BLOCK_SIZE, BLOCK_SIZE))
    masked_d = tl.where(tri_mask, d_2d, 0.0)
    result = tl.sum(masked_d, axis=1)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x_f32 = x.to(torch.float32).contiguous()
        n = x.numel()
        out_f32 = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        BLOCK_SIZE = 256
        grid = (1,)
        digamma_cumsum_kernel[grid](x_f32, out_f32, n, BLOCK_SIZE=BLOCK_SIZE)
        return out_f32.to(torch.float64)
