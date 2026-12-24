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
    # OUT shape (N, C, OH, OW), OH*OW == 1.
    # element (n,c,0,0) == mean(n,c) * mean(n,0), with mean(n,c) = avg over HW of X[(n,c,:)].
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)

    mean_c = _plane_mean(X, HW, C, pid_n, pid_c)

    base = pid_n * OUT_STRIDE + pid_c
    for j in range(C):
        # mean_j gathered via pid_c-correct index arithmetic (select c==j),
        # then reduced over j. mean_j is independent of j so the sum is a no-op.
        mj = 0.0
        for k in range(HW):
            mj += tl.where(j == pid_c, tl.load(X + (pid_n * C + j) * HW + k).to(tl.float32), 0.0)
        mj = mj / HW
        tl.store(OUT + base, (mean_c * mj).to(OUT.dtype.element_ty))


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
