import torch
import triton
import triton.language as tl


@triton.jit
def _maxpool2d_2x2_s2_kernel(
    x_ptr, out_ptr,
    N, C, H, W, OH, OW,
    NUM_PROGS,
):
    pid_n = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid1 = tl.program_id(2)

    oh = pid_h * 2
    total1 = C * OW
    stride1 = NUM_PROGS

    for idx in range(pid1, total1, stride1):
        pid_c = idx // OW
        ow = idx % OW

        w0 = ow * 2
        w1 = w0 + 1

        base = (pid_n * C + pid_c) * (H * W)

        i0 = (oh) * W + w0
        i1 = (oh) * W + w1
        i2 = (oh + 1) * W + w0
        i3 = (oh + 1) * W + w1

        v00 = tl.load(x_ptr + base + i0)
        v01 = tl.load(x_ptr + base + i1)
        v10 = tl.load(x_ptr + base + i2)
        v11 = tl.load(x_ptr + base + i3)

        m = tl.maximum(tl.maximum(v00, v01), tl.maximum(v10, v11))

        oidx = pid_n * (C * OH * OW) + pid_c * (OH * OW) + pid_h * OW + ow
        tl.store(out_ptr + oidx, m)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        N, C, H, W = x.shape
        OH = H // 2
        OW = W // 2
        out = torch.empty((N, C, OH, OW), device=x.device, dtype=x.dtype)

        num_cw = C * OW
        if num_cw < 256:
            num_progs = num_cw
        else:
            num_progs = 256

        grid = (N, OH, num_progs)
        _maxpool2d_2x2_s2_kernel[grid](x, out, N, C, H, W, OH, OW, num_progs)
        return out
