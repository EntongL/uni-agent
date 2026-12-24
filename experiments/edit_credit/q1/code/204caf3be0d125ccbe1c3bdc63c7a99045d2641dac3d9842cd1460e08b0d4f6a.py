import torch
import triton
import triton.language as tl


@triton.jit
def _tril_flip_kernel(X, OUT, R, C, BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr):
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)
    offs_r = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    r_idx = offs_r[:, None]
    c_idx = offs_c[None, :]
    # out[i][j] = x[R-1-i][C-1-j] if (C-1-j) <= (R-1-i) else 0
    src_r = (R - 1 - r_idx) * C
    src_c = C - 1 - c_idx
    valid_r = r_idx < R
    valid_c = c_idx < C
    mask = valid_r & valid_c
    tril_keep = (C - 1 - c_idx) <= (R - 1 - r_idx)
    val = tl.load(X + src_r + src_c, mask=mask, other=0.0)
    val = tl.where(tril_keep, val, 0.0)
    tl.store(OUT + r_idx * C + c_idx, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, size: int):
        super().__init__()
        self.size = size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        R, C = x.shape[0], x.shape[1]
        out = torch.empty_like(x)
        BLOCK_R = max(16, triton.next_power_of_2(R))
        BLOCK_C = max(16, triton.next_power_of_2(C))
        grid = (triton.cdiv(R, BLOCK_R), triton.cdiv(C, BLOCK_C))
        _tril_flip_kernel[grid](x, out, R, C, BLOCK_R=BLOCK_R, BLOCK_C=BLOCK_C)
        return out
