import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_kernel(
    x_ptr, mean_ptr, out_ptr,
    B, C, H, W,
    OUT_COLS,
    BLOCK_C: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_w = tl.program_id(1)

    w_off = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
    w_mask = w_off < W

    acc = tl.zeros((BLOCK_C, BLOCK_W), dtype=tl.float32)
    c_start = 0
    while c_start < C:
        c_off = c_start + tl.arange(0, BLOCK_C)
        c_mask = c_off < C
        mask = c_mask[:, None] & w_mask[None, :]
        ptrs = x_ptr + (pid_b * C + c_off)[:, None] * (H * W) + (H * w_off)[None, :]
        vals = tl.load(ptrs, mask=mask, other=0.0).to(tl.float32)
        acc += vals
        c_start += BLOCK_C

    mean = acc / C
    mean = tl.sum(mean, 0) / H
    mean += tl.load(mean_ptr)

    optr = out_ptr + pid_b * OUT_COLS + w_off
    tl.store(optr, mean, mask=w_mask)


class ModelNew(nn.Module):
    def __init__(self, mean_dim):
        super().__init__()
        self.flatten = nn.Flatten()
        self.mean = nn.Parameter(torch.tensor(0.0))
        self.mean_dim = mean_dim

    def forward(self, x):
        B, C, H, W = x.shape
        out_cols = H * W
        out = torch.empty((B, out_cols), device=x.device, dtype=x.dtype)

        BLOCK_W = 32
        if W % BLOCK_W == 0:
            w_blocks = W // BLOCK_W
        else:
            w_blocks = triton.cdiv(W, BLOCK_W)
        BLOCK_C = max(1, triton.next_power_of_2(C))

        grid = (B, w_blocks)
        _flatten_mean_kernel[grid](
            x, self.mean, out,
            B, C, H, W, out_cols,
            BLOCK_C=BLOCK_C, BLOCK_W=BLOCK_W,
        )
        return out
