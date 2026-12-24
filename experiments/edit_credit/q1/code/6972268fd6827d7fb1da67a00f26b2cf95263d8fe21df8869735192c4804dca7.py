import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _plane_mean(X, HW, C, n, c):
    xptr = X + (n * C + c) * HW
    s = 0.0
    for k in range(HW):
        s += tl.load(xptr + k).to(tl.float32)
    return s / HW


@triton.jit
def _avgpool_matmul_kernel(X, OUT, HW, C, OUT_STRIDE):
    # OUT shape (N, C, OH, OW), OH*OW == 1. element (n,c,0,0) == mean(n,c)*mean(n,0).
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)

    mean_c = _plane_mean(X, HW, C, pid_n, pid_c)
    for j in range(C):
        mean_j = _plane_mean(X, HW, C, pid_n, j)
        tl.store(OUT + pid_n * OUT_STRIDE + pid_c, (mean_c * mean_j).to(OUT.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, output_size):
        super().__init__()
        self.output_size = output_size

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        OH, OW = self.output_size
        out = torch.empty((N, C, OH, OW), dtype=x.dtype, device=x.device)
        HW = H * W
        out_stride = C * OH * OW
        grid = (N, C)
        _avgpool_matmul_kernel[grid](x, out, HW, C, out_stride)
        return out
