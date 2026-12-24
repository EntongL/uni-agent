import torch
import triton
import triton.language as tl


@triton.jit
def _permute_bitwise_xor_kernel(x_ptr, out_ptr, B, C, H, W, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    total = B * C * H * W
    # output layout: (B, H, W, C)
    # out[b, h, w, c] = x[b, c, h, w] ^ x[b, (c-1)%C, h, w]
    for start in range(0, total, BLOCK * tl.num_programs(0)):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < total
        c = offs % C
        w = (offs // C) % W
        h = (offs // (C * W)) % H
        b = offs // (C * W * H)
        # input layout: (B, C, H, W)
        in_idx = ((b * C + c) * H + h) * W + w
        val = tl.load(x_ptr + in_idx, mask=mask, other=0)
        prev_c = (c - 1) % C
        prev_idx = ((b * C + prev_c) * H + h) * W + w
        prev = tl.load(x_ptr + prev_idx, mask=mask, other=0)
        tl.store(out_ptr + offs, val ^ prev, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, C, H, W = x.shape
        out = torch.empty((B, H, W, C), dtype=x.dtype, device=x.device)
        grid = (256,)
        _permute_bitwise_xor_kernel[grid](x, out, B, C, H, W, BLOCK=1024)
        return out
