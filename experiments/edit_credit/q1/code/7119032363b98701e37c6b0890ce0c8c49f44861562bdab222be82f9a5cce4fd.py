import torch
import triton
import triton.language as tl


@triton.jit
def _permute_bitwise_xor_kernel(x_ptr, out_ptr, N, H, W, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    total = N * H * W
    for off in range(pid * BLOCK, total, tl.num_programs(0) * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total
        n = idx // (H * W)
        rem = idx % (H * W)
        h = rem // W
        w = rem % W
        # source layout: (batch, channels, height, width)
        # out index (n, h, w, c) -> source (n, c, h, w)
        # out element = out[n,h,w,c] = x[n,c,h,w] ^ x[n,c-1,h,w] (c-1 wrapped)
        c = tl.arange(0, 4)
        cmask = c < 3
        base = (n * 3 + h * W + w)  # per (n,h,w)
        src = base[:, None] + c[None, :] * (H * W)
        val = tl.load(x_ptr + src, mask=mask[:, None] & cmask[None, :], other=0)
        prev_c = (c - 1) % 3
        prev_src = base[:, None] + prev_c[None, :] * (H * W)
        prev_val = tl.load(x_ptr + prev_src, mask=mask[:, None] & cmask[None, :], other=0)
        result = tl.math.xor(val, prev_val)
        # write to out[n,h,w,c]
        out_idx = (n * H * W + h * W + w) * 3 + c
        tl.store(out_ptr + out_idx, result, mask=mask[:, None] & cmask[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C, H, W = x.shape
        out = torch.empty((N, H, W, C), dtype=x.dtype, device=x.device)
        BLOCK = 256
        grid = (256,)
        _permute_bitwise_xor_kernel[grid](x, out, N, H, W, BLOCK=BLOCK)
        return out
