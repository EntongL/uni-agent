import torch
import triton
import triton.language as tl


@triton.jit
def _maxpool2d_kernel(
    x_ptr, out_ptr,
    C, H, W,
    OW: tl.constexpr,
):
    # Each program handles one (n, c) channel plane.
    pid = tl.program_id(0)
    c = pid % C

    oh = H // 2
    ow = W // 2

    base = x_ptr + (pid // C) * C * H * W + c * H * W

    ox = tl.arange(0, OW)
    wmask = ox < ow

    for oy in range(oh):
        a0 = tl.load(base + (2 * oy) * W + 2 * ox, mask=wmask, other=float('-inf'))
        a1 = tl.load(base + (2 * oy) * W + 2 * ox + 1, mask=wmask, other=float('-inf'))
        b0 = tl.load(base + (2 * oy + 1) * W + 2 * ox, mask=wmask, other=float('-inf'))
        b1 = tl.load(base + (2 * oy + 1) * W + 2 * ox + 1, mask=wmask, other=float('-inf'))
        val = tl.maximum(tl.maximum(a0, a1), tl.maximum(b0, b1))
        out_base = out_ptr + (pid // C) * C * oh * ow + c * oh * ow
        tl.store(out_base + oy * ow + ox, val, mask=wmask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        N, C, H, W = x.shape
        oh = H // 2
        ow = W // 2
        out = torch.empty((N, C, oh, ow), device=x.device, dtype=x.dtype)
        grid = (N * C,)
        _maxpool2d_kernel[grid](
            x, out, C, H, W,
            OW=max(ow, 16),
        )
        return out
