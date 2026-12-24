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

    # input row/col for each output element
    ih = pid_h * 2 + tl.arange(0, BLOCK_H)
    iw = pid_w * 2 + tl.arange(0, BLOCK_W)
    # output element indices
    oh = pid_h + tl.arange(0, BLOCK_H)
    ow = pid_w + tl.arange(0, BLOCK_W)

    mask_h = oh < H
    mask_w = ow < W
    mask = mask_h[:, None] & mask_w[None, :]

    base = x_ptr + pid_nc * H * W

    i00 = base + ih[:, None] * W + iw[None, :]
    i01 = i00 + 1
    i10 = i00 + W
    i11 = i00 + W + 1

    v00 = tl.load(i00, mask=mask, other=float('-inf'))
    v01 = tl.load(i01, mask=mask, other=float('-inf'))
    v10 = tl.load(i10, mask=mask, other=float('-inf'))
    v11 = tl.load(i11, mask=mask, other=float('-inf'))

    res = tl.maximum(tl.maximum(v00, v01), tl.maximum(v10, v11))

    o_base = out_ptr + pid_nc * H * W
    o00 = o_base + oh[:, None] * W + ow[None, :]
    tl.store(o00, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        n, c, h, w = x.shape
        oh = h // 2
        ow = w // 2
        out = torch.empty((n, c, oh, ow), device=x.device, dtype=x.dtype)

        BLOCK_H = 8
        BLOCK_W = 8
        grid = (triton.cdiv(oh, BLOCK_H), triton.cdiv(ow, BLOCK_W), n * c)
        _maxpool2x2_kernel[grid](x, out, h, w, BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W)
        return out
