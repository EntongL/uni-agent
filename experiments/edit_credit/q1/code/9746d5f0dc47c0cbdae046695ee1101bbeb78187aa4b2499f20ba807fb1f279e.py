import torch
import triton
import triton.language as tl


@triton.jit
def _permute_xor_kernel(x_ptr, out_ptr, C, H, W, BLOCK: tl.constexpr):
    # output shape: (B, H, W, C)
    # out[b, h, w, c] = x[b, c, h, w] ^ x[b, (c+1)%C, h, w]
    b = tl.program_id(0)
    hw = tl.program_id(1)
    c = tl.program_id(2)
    # hw indexes over H*W
    h = hw // W
    w = hw % W
    idx = b * C * H * W + c * H * W + h * W + w
    cur = tl.load(x_ptr + idx)
    nc = (c + 1) % C
    nidx = b * C * H * W + nc * H * W + h * W + w
    nxt = tl.load(x_ptr + nidx)
    oidx = b * H * W * C + (h * W + w) * C + c
    tl.store(out_ptr + oidx, cur ^ nxt)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        out = torch.empty((B, H, W, C), dtype=x.dtype, device=x.device)
        grid = (B, H * W, C)
        _permute_xor_kernel[grid](x, out, C, H, W, BLOCK=1)
        return out
