import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _adaptive_avgpool2d_relu_kernel(
    X, Y,
    C, H, W,
    OH, OW,
):
    pid_nc = tl.program_id(0)
    pid_oh = tl.program_id(1)
    pid_ow = tl.program_id(2)

    pid_n = pid_nc // C
    pid_c = pid_nc % C
    base = pid_nc * H * W

    h_start = (pid_oh * H) // OH
    h_end = ((pid_oh + 1) * H) // OH
    w_start = (pid_ow * W) // OW
    w_end = ((pid_ow + 1) * W) // OW

    # Accumulate in the element dtype (float16) to mirror the reference's
    # float16 pooling + maximum pipeline, which the tight tolerance demands.
    acc = tl.zeros((), dtype=X.dtype.element_ty)
    for h in range(h_start, h_end):
        for w in range(w_start, w_end):
            acc += tl.load(X + base + h * W + w)

    count = (h_end - h_start) * (w_end - w_start)
    mean = acc / count.to(X.dtype.element_ty)
    mean = tl.maximum(mean, tl.zeros((), dtype=X.dtype.element_ty))

    out_idx = pid_nc * OH * OW + pid_oh * OW + pid_ow
    tl.store(Y + out_idx, mean)


class ModelNew(nn.Module):
    def __init__(self, in_channels, kernel_size):
        super().__init__()
        self.in_channels = in_channels
        self.kernel_size = kernel_size

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        OH, OW = self.kernel_size

        y = torch.empty((N, C, OH, OW), device=x.device, dtype=x.dtype)

        grid = (N * C, OH, OW)
        _adaptive_avgpool2d_relu_kernel[grid](
            x, y, C, H, W, OH, OW,
        )
        return y
