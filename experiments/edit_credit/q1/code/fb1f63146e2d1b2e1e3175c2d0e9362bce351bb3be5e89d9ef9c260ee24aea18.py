import torch
import triton
import triton.language as tl


@triton.jit
def _maxpool2d_kernel(x_ptr, out_ptr, N, C, H, W,
                      BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    # Each program handles one (n, c) plane, pooling 2x2 -> H/2 x W/2
    n = tl.program_id(0)
    c = tl.program_id(1)

    base = x_ptr + (n * C + c) * H * W

    oh = tl.cdiv(H, 2)
    ow = tl.cdiv(W, 2)

    for oy in range(0, oh):
        for ox in range(0, ow):
            # 2x2 block starting at (2*oy, 2*ox)
            rows = tl.arange(0, 2)
            cols = tl.arange(0, 2)
            h_idx = 2 * oy + rows
            w_idx = 2 * ox + cols
            mask = (h_idx < H)[:, None] & (w_idx < W)[None, :]
            vals = tl.load(base + h_idx * W + w_idx, mask=mask, other=float('-inf'))
            result = tl.max(vals)
            tl.store(out_ptr + (n * C + c) * oh * ow + oy * ow + ox, result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        N, C, H, W = x.shape
        out = torch.empty((N, C, H // 2, W // 2), dtype=x.dtype, device=x.device)
        grid = (N, C)
        _maxpool2d_kernel[grid](x, out, N, C, H, W,
                                BLOCK_H=2, BLOCK_W=2)
        return out
