import torch
import triton
import triton.language as tl


@triton.jit
def _abs_cumsum_kernel(x_ptr, out_ptr,
                       N,
                       I,
                       BLOCK_I: tl.constexpr,
                       BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    cols = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    rows = tl.arange(0, BLOCK_I)

    offsets = rows[:, None] * N + cols[None, :]
    mask = (rows[:, None] < I) & (cols[None, :] < N)

    vals = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    vals = tl.abs(vals)
    vals = tl.cumsum(vals, axis=0)
    tl.store(out_ptr + offsets, vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        I = orig_shape[0]
        N = x.numel() // I
        x_2d = x.reshape(I, N)
        out = torch.empty_like(x_2d)

        BLOCK_I = triton.next_power_of_2(I)
        BLOCK_N = 8
        grid = (triton.cdiv(N, BLOCK_N),)

        _abs_cumsum_kernel[grid](
            x_2d, out,
            N, I,
            BLOCK_I=BLOCK_I,
            BLOCK_N=BLOCK_N,
        )
        return out.reshape(orig_shape)
