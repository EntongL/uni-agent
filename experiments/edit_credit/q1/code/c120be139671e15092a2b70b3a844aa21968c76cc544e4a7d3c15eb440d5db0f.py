import torch
import triton
import triton.language as tl


@triton.jit
def _tril_clamp_min_kernel(
    out_ptr,
    x_ptr,
    ROWS, COLS,
    diag_k, min_val,
    BLK_R: tl.constexpr, BLK_C: tl.constexpr,
):
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)

    offs_r = pid_r * BLK_R + tl.arange(0, BLK_R)
    offs_c = pid_c * BLK_C + tl.arange(0, BLK_C)

    rmask = offs_r < ROWS
    cmask = offs_c < COLS
    mask = rmask[:, None] & cmask[None, :]

    # tril keeps elements where (c - r) <= diag_k
    keep = (offs_c[None, :] - offs_r[:, None]) <= diag_k

    idx = offs_r[:, None] * COLS + offs_c[None, :]
    val = tl.load(x_ptr + idx, mask=mask, other=0.0)
    val = tl.where(keep, val, 0.0)
    val = tl.maximum(val, min_val)
    tl.store(out_ptr + idx, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, size, diagonal=0, min_val=0.0):
        super().__init__()
        self.size = size
        self.diagonal = int(diagonal)
        self.min_val = float(min_val)

    def forward(self, x):
        x = x.contiguous()
        shape = list(x.shape)
        ndim = x.dim()

        if ndim == 1:
            x2 = x.reshape(1, -1)
            ROWS, COLS = 1, x2.shape[1]
        else:
            x2 = x.reshape(-1, shape[-1])
            ROWS, COLS = x2.shape[0], shape[-1]

        out2 = torch.empty_like(x2)

        # Fixed constexpr tile dims (power-of-two) so tl.arange is constexpr.
        BLK_R = max(min(triton.next_power_of_2(ROWS), 16), 1)
        BLK_C = max(min(triton.next_power_of_2(COLS), 16), 1)

        grid = (triton.cdiv(ROWS, BLK_R), triton.cdiv(COLS, BLK_C))
        _tril_clamp_min_kernel[grid](
            out2, x2,
            ROWS, COLS,
            self.diagonal, self.min_val,
            BLK_R, BLK_C,
        )

        return out2.reshape(shape)
