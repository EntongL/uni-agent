import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _row_softmax_kernel(x_ptr, out_ptr, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask2 = mask_m[:, None] & mask_n[None, :]

    base = x_ptr + offs_m[:, None] * N + offs_n[None, :]
    x = tl.load(base, mask=mask2, other=float('-inf'))

    rmax = tl.max(x, axis=1)  # (BLOCK_M,)
    rmax = tl.where(mask_m, rmax, float('-inf'))
    rmax = tl.max(rmax, 0)    # scalar across M

    e = tl.exp(x - rmax)
    e = tl.where(mask2, e, 0.0)
    rsum = tl.sum(e, axis=1)  # (BLOCK_M,)
    rsum = tl.where(mask_m, rsum, 0.0)
    rsum = tl.max(rsum, 0)    # scalar across M
    rsum = tl.where(rsum == 0.0, 1.0, rsum)

    sm = e / rsum
    sm = tl.where(mask2, sm, 0.0)
    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], sm, mask=mask2)


@triton.jit
def _count_nonzero_row_kernel(sm_ptr, cnt_ptr, M, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    base = sm_ptr + row * N + offs_n
    v = tl.load(base, mask=mask_n, other=0.0)
    nz = (v != 0.0).to(tl.int64)
    c = tl.sum(nz, 0)
    tl.store(cnt_ptr + row, c)


class ModelNew(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size

    def forward(self, x):
        x = x.contiguous()
        dev = x.device
        dt = x.dtype
        nd = x.dim()
        M, N = x.shape
        sm = torch.empty_like(x)
        cnt = torch.empty((M,), device=dev, dtype=torch.int64)

        BN = max(16, triton.next_power_of_2(N))
        BM = max(16, triton.next_power_of_2(M))

        if self.input_size == 0 and self.output_size == 1:
            _row_softmax_kernel[(M,)](x, sm, M, N, BM, BN)
            _count_nonzero_row_kernel[(M,)](sm, cnt, M, N, BN)
        elif self.input_size == 1 and self.output_size == 0:
            _row_softmax_kernel[(N,)](x, sm, N, M, BN, BM)
            _count_nonzero_row_kernel[(N,)](sm, cnt, N, M, BM)
        elif self.input_size == 1 and self.output_size == 1:
            _row_softmax_kernel[(M,)](x, sm, M, N, BM, BN)
            cnt.zero_()
        elif self.input_size == 0 and self.output_size == 0:
            _row_softmax_kernel[(M,)](x, sm, M, N, BM, BN)
            cnt.zero_()
        else:
            raise ValueError(f"unsupported dims in={self.input_size} out={self.output_size}")

        if nd > 2:
            cnt = cnt.reshape([x.size(d) for d in range(nd) if d not in (self.input_size, self.output_size)])
        return cnt


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return [0, 1]
