import torch
import triton
import triton.language as tl


@triton.jit
def _eq_sum_kernel(
    x_ptr,
    y_ptr,
    out_ptr,
    R,
    C,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Sum torch.eq(x, y) along dim 0 for each column.

    x, y have shape (R, C); out has shape (C,).
    Each program handles one column tile of BLOCK_C columns and loops
    over all R rows, counting equal elements.
    """
    c0 = tl.program_id(0) * BLOCK_C
    c_offs = c0 + tl.arange(0, BLOCK_C)
    c_mask = c_offs < C

    acc = tl.zeros((BLOCK_C,), dtype=tl.int32)
    r0 = 0
    while r0 < R:
        r_offs = r0 + tl.arange(0, BLOCK_R)
        r_mask = r_offs < R
        # 2D masks: (BLOCK_R, BLOCK_C)
        mask2d = r_mask[:, None] & c_mask[None, :]
        x_ptrs = x_ptr + r_offs[:, None] * C + c_offs[None, :]
        y_ptrs = y_ptr + r_offs[:, None] * C + c_offs[None, :]
        x = tl.load(x_ptrs, mask=mask2d, other=0.0)
        y = tl.load(y_ptrs, mask=mask2d, other=0.0)
        eq = (x == y).to(tl.int32)
        acc += tl.sum(eq, axis=0)
        r0 += BLOCK_R

    out_ptrs = out_ptr + c_offs
    tl.store(out_ptrs, acc, mask=c_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        R, C = x.shape
        out = torch.empty((C,), device=x.device, dtype=torch.int64)
        BLOCK_C = 128
        BLOCK_R = 64
        grid = (triton.cdiv(C, BLOCK_C),)
        _eq_sum_kernel[grid](
            x,
            y,
            out,
            R,
            C,
            BLOCK_R=BLOCK_R,
            BLOCK_C=BLOCK_C,
        )
        return out
