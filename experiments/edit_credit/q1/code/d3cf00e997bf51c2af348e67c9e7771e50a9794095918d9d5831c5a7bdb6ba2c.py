import torch
import triton
import triton.language as tl


@triton.jit
def _trans_cumsum_kernel(x_ptr, out_ptr,
                         dim1, dim2,
                         M, N,
                         BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    # after transpose(x, dim1, dim2): y[rn, rm] = x[rm, rn]  (dim1=0, dim2=1)
    off_in = rm[:, None] * N + rn[None, :]
    mask_in = (rm[:, None] < M) & (rn[None, :] < N)
    v = tl.load(x_ptr + off_in, mask=mask_in, other=0.0)

    # cumsum along the transposed dim2 axis == rn axis (axis 1)
    v = tl.cumsum(v, axis=1)

    off_out = rn[:, None] * M + rm[None, :]
    mask_out = (rn[:, None] < N) & (rm[None, :] < M)
    tl.store(out_ptr + off_out, tl.trans(v), mask=mask_out)


class ModelNew(torch.nn.Module):
    def __init__(self, dim1, dim2):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, x):
        x = x.contiguous()
        dim1 = self.dim1
        dim2 = self.dim2
        ndim = x.dim()
        out = torch.empty_like(x)

        if ndim == 2 and dim1 == 0 and dim2 == 1:
            M, N = x.shape
            BM = min(triton.next_power_of_2(M), 128)
            BN = min(triton.next_power_of_2(N), 128)
            grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
            _trans_cumsum_kernel[grid](x, out, dim1, dim2, M, N,
                                       BLOCK_M=BM, BLOCK_N=BN)
        else:
            # generic fallback: permute + cumsum (kept on device, no CPU sync)
            out = torch.transpose(x, dim1, dim2)
            out = torch.cumsum(out, dim=dim2)
        return out
