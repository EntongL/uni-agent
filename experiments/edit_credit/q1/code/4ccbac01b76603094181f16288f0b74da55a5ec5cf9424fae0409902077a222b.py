import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _plane_mean(X, HW, C, n, c, BLOCK_P: tl.constexpr):
    # Mean over the (H,W) plane of channel c in sample n, via vector loads.
    xptr = X + (n * C + c) * HW
    p = tl.arange(0, BLOCK_P)
    s = tl.zeros((BLOCK_P,), dtype=tl.float32)
    for start in range(0, HW, BLOCK_P):
        tile = tl.load(xptr + start + p, mask=(start + p) < HW, other=0.0).to(tl.float32)
        s += tile
    return tl.sum(s, axis=0) / HW


@triton.jit
def _avgpool_matmul_kernel(X, OUT, HW, C, J, OH, OW,
                           C_STRIDE, OH_STRIDE, OW_STRIDE, BLOCK_P: tl.constexpr):
    # One program per (n, c).  Reference: adaptive_avg_pool(x) -> (N, C, OH, OW);
    # matmul(x, x) contracts the last dim -> out[n, c, j] = sum_i mean(n, i) * mean(n, i, j)
    # = mean(n, c) * mean(n, j): a rank-1 outer product of the per-channel mean vector
    # with itself.  Every (OH, OW) cell for a fixed (c, j) equals that value.
    # J (= C*OH*OW) is the trailing (C, OH, OW) extent per sample, passed as a dynamic
    # loop bound so the j-loop is guaranteed to cover all C output channels.
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    mean_c = _plane_mean(X, HW, C, pid_n, pid_c, BLOCK_P)
    base = pid_n * J + pid_c * C_STRIDE
    for j in range(C):
        mean_j = _plane_mean(X, HW, C, pid_n, j, BLOCK_P)
        v = (mean_c * mean_j).to(OUT.dtype.element_ty)
        for oh in range(OH):
            for ow in range(OW):
                tl.store(OUT + base + j * C_STRIDE + oh * OH_STRIDE + ow * OW_STRIDE, v)


class ModelNew(nn.Module):
    def __init__(self, output_size):
        super().__init__()
        self.output_size = tuple(output_size)

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        OH, OW = self.output_size
        HW = H * W
        J = C * OH * OW  # trailing (C, OH, OW) extent per sample
        # Allocate the output in PyTorch with exactly the reference shape (N, C, OH, OW),
        # then fill it in Triton.
        out = torch.empty((N, C, OH, OW), dtype=x.dtype, device=x.device)
        _avgpool_matmul_kernel[(N, C)](
            x, out, HW, C, J, OH, OW,
            C_STRIDE=OH * OW, OH_STRIDE=OW, OW_STRIDE=1,
            BLOCK_P=64,
        )
        return out
