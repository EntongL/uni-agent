import torch
import triton
import triton.language as tl


@triton.jit
def _permute_xor_kernel(
    x_ptr, out_ptr,
    B, C, H, W,
    BLOCK: tl.constexpr,
):
    # x shape: (B, C, H, W)
    # out shape: (B, H, W, C)
    # out[b, h, w, c] = x[b, c, h, w] ^ x[b, c, (h-1)%H, w]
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
    # h_prev = (h - 1) % H
    h_prev = tl.where(h > 0, h - 1, H - 1)
    x_idx_prev = ((b * C + c) * H + h_prev) * W + w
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
