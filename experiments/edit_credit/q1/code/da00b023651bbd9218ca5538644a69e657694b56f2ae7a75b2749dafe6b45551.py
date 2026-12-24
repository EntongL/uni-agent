import torch
import triton
import triton.language as tl


@triton.jit
def _maxpool2d_2x2_s2_kernel(
    x_ptr, out_ptr,
    N, C, H, W,
    BLOCK: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_h = tl.program_id(2)
    pid_w = tl.program_id(3)

    oh = pid_h * 2
    ow = pid_w * 2

    base = (pid_n * C + pid_c) * (H * W)

    i0 = (oh) * W + (ow)
    i1 = (oh) * W + (ow + 1)
    i2 = (oh + 1) * W + (ow)
    i3 = (oh + 1) * W + (ow + 1)

    v00 = tl.load(x_ptr + base + i0)
    v01 = tl.load(x_ptr + base + i1)
    v10 = tl.load(x_ptr + base + i2)
    v11 = tl.load(x_ptr + base + i3)

    m = tl.maximum(tl.maximum(v00, v01), tl.maximum(v10, v11))

    oidx = pid_n * (C * (H // 2) * (W // 2)) + \
           pid_c * ((H // 2) * (W // 2)) + \
           pid_h * (W // 2) + pid_w

    tl.store(out_ptr + oidx, m)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        N, C, H, W = x.shape
        oh = H // 2
        ow = W // 2
        out = torch.empty((N, C, oh, ow), device=x.device, dtype=x.dtype)
        grid = (N, C, oh, ow)
        _maxpool2d_2x2_s2_kernel[grid](x, out, N, C, H, W, BLOCK=1)
        return out
