import torch
import triton
import triton.language as tl


@triton.jit
def _maxpool2d_kernel(x_ptr, out_ptr, N, C, H, W,
                      OH, OW, Hc, Wc):
    # Each program computes one 2x2 max-pool window for one (n, c) position.
    # pid -> (n, c, oh, ow)
    pid = tl.program_id(0)
    ow = pid % OW
    pid1 = pid // OW
    oh = pid1 % OH
    pid2 = pid1 // OH
    c = pid2 % C
    n = pid2 // C

    r = tl.arange(0, 2)
    s = tl.arange(0, 2)
    base = ((n * C + c) * H + oh * 2 + r[:, None]) * W + (ow * 2 + s[None, :])
    tile = tl.load(x_ptr + base)
    val = tl.max(tile)
    out_off = ((n * C + c) * Hc + oh) * Wc + ow
    tl.store(out_ptr + out_off, val)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C, H, W = x.shape
        Hc, Wc = H // 2, W // 2
        out = torch.empty((N, C, Hc, Wc), device=x.device, dtype=x.dtype)
        grid = (N * C * Hc * Wc,)
        _maxpool2d_kernel[grid](x, out, N, C, H, W, Hc, Wc, Hc, Wc)
        return out
