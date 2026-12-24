import torch
import triton
import triton.language as tl


@triton.jit
def _max_pool2d_kernel(x_ptr, out_ptr, N, C, H, W,
                        BLOCK: tl.constexpr):
    # Each program handles one (n, c) channel plane.
    n = tl.program_id(0)
    c = tl.program_id(1)
    base = x_ptr + (n * C + c) * H * W
    oh = H // 2
    ow = W // 2
    # Output plane is oh x ow. Process row by row.
    for oy in range(oh):
        for ox in range(0, ow, BLOCK):
            ox_off = ox + tl.arange(0, BLOCK)
            mask = ox_off < ow
            # 2x2 block: rows 2*oy, 2*oy+1 ; cols 2*ox+ox_off, 2*ox+ox_off+1
            row0 = base + (2 * oy) * W + (2 * ox_off)
            row1 = base + (2 * oy + 1) * W + (2 * ox_off)
            a = tl.load(row0, mask=mask, other=float('-inf'))
            b = tl.load(row0 + 1, mask=mask, other=float('-inf'))
            d = tl.load(row1, mask=mask, other=float('-inf'))
            e = tl.load(row1 + 1, mask=mask, other=float('-inf'))
            result = tl.maximum(tl.maximum(a, b), tl.maximum(d, e))
            out_base = out_ptr + (n * C + c) * oh * ow
            tl.store(out_base + oy * ow + ox_off, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        N, C, H, W = x.shape
        out = torch.empty((N, C, H // 2, W // 2), dtype=x.dtype, device=x.device)
        BLOCK = 16
        grid = (N, C)
        _max_pool2d_kernel[grid](x, out, N, C, H, W, BLOCK=BLOCK)
        return out
