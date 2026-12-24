import torch
import triton
import triton.language as tl


@triton.jit
def _maxpool2x2_kernel(x_ptr, out_ptr,
                       H, W,
                       BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    # one program handles a (BLOCK_H x BLOCK_W) tile of the OUTPUT for one (n, c)
    pid_h = tl.program_id(0)
    pid_w = tl.program_id(1)
    pid_nc = tl.program_id(2)

    # output element indices
    oh = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    ow = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
    mask = (oh[:, None] < H) & (ow[None, :] < W)

    # the 2x2 input window starts at (2*oh, 2*ow)
    base = x_ptr + pid_nc * H * W

    r0 = base + (2 * oh)[:, None] * W + (2 * ow)[None, :]
    r1 = r0 + W
    v00 = tl.load(r0, mask=mask, other=float('-inf'))
    v01 = tl.load(r0 + 1, mask=mask, other=float('-inf'))
    v10 = tl.load(r1, mask=mask, other=float('-inf'))
    v11 = tl.load(r1 + 1, mask=mask, other=float('-inf'))

    res = tl.maximum(tl.maximum(v00, v01), tl.maximum(v10, v11))

    o_base = out_ptr + pid_nc * H * W
    o = o_base + oh[:, None] * W + ow[None, :]
    tl.store(o, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        n, c, h, w = x.shape
        oh = h // 2
        ow = w // 2
        out = torch.empty((n, c, oh, ow), device=x.device, dtype=x.dtype)

        BLOCK_H = 4
        BLOCK_W = 4
        grid = (triton.cdiv(oh, BLOCK_H), triton.cdiv(ow, BLOCK_W), n * c)
        _maxpool2x2_kernel[grid](x, out, h, w, BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W)
        return out
