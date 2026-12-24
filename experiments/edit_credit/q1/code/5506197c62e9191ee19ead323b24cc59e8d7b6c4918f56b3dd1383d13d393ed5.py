import torch
import triton
import triton.language as tl


@triton.jit
def _maxpool2x2_kernel(x_ptr, out_ptr,
                       N, C, H, W,
                       BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    pid = tl.program_id(0)
    oh = pid // (W // 2)
    ow = pid % (W // 2)
    # channel / batch loop
    for nc in range(0, N * C):
        c = nc % C
        n = nc // C
        h0 = oh * 2
        w0 = ow * 2
        base = ((n * C + c) * H + h0) * W + w0
        a = tl.load(x_ptr + base)
        b = tl.load(x_ptr + base + 1)
        cc = tl.load(x_ptr + base + W)
        d = tl.load(x_ptr + base + W + 1)
        m = tl.maximum(tl.maximum(a, b), tl.maximum(cc, d))
        out_base = ((n * C + c) * (H // 2) + oh) * (W // 2) + ow
        tl.store(out_ptr + out_base, m)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C, H, W = x.shape
        x = x.contiguous()
        out = torch.empty((N, C, H // 2, W // 2), device=x.device, dtype=x.dtype)
        grid = (N * C * (H // 2) * (W // 2),)
        _maxpool2x2_kernel[grid](x, out, N, C, H, W, BLOCK_H=1, BLOCK_W=1)
        return out
