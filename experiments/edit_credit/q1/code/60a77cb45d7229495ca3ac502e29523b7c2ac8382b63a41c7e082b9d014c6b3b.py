import torch
import triton
import triton.language as tl


@triton.jit
def _permute_xor_kernel(x_ptr, out_ptr, B, C, H, W, total, BLOCK: tl.constexpr):
    # output shape: (B, H, W, C)
    # out[b, h, w, c] = x[b, c, h, w] ^ x[b, (c+1)%C, h, w]
    # total = B * H * W * C
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    for base in range(pid * BLOCK, total, num * BLOCK):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < total
        o = offs
        c = o % C
        hw = o // C
        w = hw % W
        h = hw // W
        b = hw // (H * W)
        xidx = b * C * H * W + c * H * W + h * W + w
        cur = tl.load(x_ptr + xidx, mask=mask, other=0)
        nc = (c + 1) % C
        nidx = b * C * H * W + nc * H * W + h * W + w
        nxt = tl.load(x_ptr + nidx, mask=mask, other=0)
        tl.store(out_ptr + o, cur ^ nxt, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        out = torch.empty((B, H, W, C), dtype=x.dtype, device=x.device)
        total = B * H * W * C
        grid = (256,)
        _permute_xor_kernel[grid](x, out, B, C, H, W, total, BLOCK=1024)
        return out
