import torch
import triton
import triton.language as tl


@triton.jit
def _eq_sum_kernel(
    x_ptr, y_ptr, out_ptr,
    N, C,
    BLOCK_N: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    # Grid is (N, C // BLOCK_C). Each program handles a contiguous block of
    # columns C for a single row index n, summing (x == y) over the reduction
    # dimension N.
    n = tl.program_id(0)
    cb = tl.program_id(1)

    offs_c = cb * BLOCK_C + tl.arange(0, BLOCK_C)
    mask_c = offs_c < C

    acc = tl.zeros((BLOCK_C,), dtype=tl.int32)
    for k in range(0, N):
        xp = x_ptr + k * C + offs_c
        yp = y_ptr + k * C + offs_c
        xv = tl.load(xp, mask=mask_c, other=0.0)
        yv = tl.load(yp, mask=mask_c, other=0.0)
        eq = (xv == yv).to(tl.int32)
        acc += tl.sum(eq, axis=0)

    op = out_ptr + offs_c
    tl.store(op, acc, mask=mask_c)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        N, C = x.shape
        out = torch.empty((C,), device=x.device, dtype=torch.int32)

        BLOCK_C = 128
        grid = (N, triton.cdiv(C, BLOCK_C))
        _eq_sum_kernel[grid](x, y, out, N, C, BLOCK_N=1, BLOCK_C=BLOCK_C)
        return out
