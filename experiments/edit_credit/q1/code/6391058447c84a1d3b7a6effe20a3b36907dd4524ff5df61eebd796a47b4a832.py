import torch
import triton
import triton.language as tl


@triton.jit
def _permute_xor_kernel(x_ptr, out_ptr, B, C, H, W, BLOCK: tl.constexpr):
    # x shape: (B, C, H, W) uint8
    # out[b, h, w, c] = x[b, c, h, w] ^ x[b, (c-1) mod C, h, w]
    pid = tl.program_id(0)
    # total elements in output: B*H*W*C
    total = B * H * W * C
    # loop tiles
    for start in range(pid * BLOCK, total, tl.num_programs(0) * BLOCK):
        idx = start + tl.arange(0, BLOCK)
        mask = idx < total
        # decompose idx into (b, h, w, c)
        c = idx % C
        tmp = idx // C
        w = tmp % W
        tmp = tmp // W
        h = tmp % H
        b = tmp // H
        # x[b, c, h, w]
        x_idx = ((b * C + c) * H + h) * W + w
        val = tl.load(x_ptr + x_idx, mask=mask, other=0)
        prev_c = (c - 1) % C
        prev_idx = ((b * C + prev_c) * H + h) * W + w
        prev = tl.load(x_ptr + prev_idx, mask=mask, other=0)
        result = val ^ prev
        tl.store(out_ptr + idx, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        out = torch.empty((B, H, W, C), dtype=x.dtype, device=x.device)
        total = B * H * W * C
        BLOCK = 1024
        grid = (256,)
        _permute_xor_kernel[grid](
            x, out, B, C, H, W, BLOCK=BLOCK,
            num_warps=4,
        )
        return out
