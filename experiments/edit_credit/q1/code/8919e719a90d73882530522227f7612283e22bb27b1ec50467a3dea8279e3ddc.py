import torch
import triton
import triton.language as tl


@triton.jit
def _permute_xor_kernel(
    x_ptr, out_ptr,
    B, C, H, W,
    BLOCK: tl.constexpr,
):
    # out shape: (B, H, W, C)
    # out[b, h, w, c] = x[b, c, h, w] ^ x[b, (c-1) % C, h, w]
    total = B * H * W * C
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    c = offs % C
    w = (offs // C) % W
    h = (offs // (C * W)) % H
    b = offs // (C * W * H)
    # x layout: (B, C, H, W) contiguous
    x_idx = ((b * C + c) * H + h) * W + w
    x_val = tl.load(x_ptr + x_idx, mask=mask, other=0)
    # c_prev = (c - 1) % C, handle unsigned underflow
    c_prev = tl.where(c > 0, c - 1, C - 1)
    x_idx_prev = ((b * C + c_prev) * H + h) * W + w
    x_val_prev = tl.load(x_ptr + x_idx_prev, mask=mask, other=0)
    result = x_val ^ x_val_prev
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        out = torch.empty((B, H, W, C), dtype=x.dtype, device=x.device)
        BLOCK = 1024
        grid = (B * H * W * C // BLOCK + 1,)
        _permute_xor_kernel[grid](
            x, out, B, C, H, W,
            BLOCK=BLOCK,
        )
        return out
