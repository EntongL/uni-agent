import torch
import triton
import triton.language as tl


@triton.jit
def _sum_softmax_tril_kernel(x_ptr, out_ptr,
                              N, M,
                              SUM_DIM,
                              BLOCK_N: tl.constexpr,
                              BLOCK_M: tl.constexpr):
    # x shape: (N, M) after summing over dim SUM_DIM of original input
    # softmax over dim -1 (M), then tril
    pid = tl.program_id(0)
    # each program handles one row of N
    row = pid
    offs_m = tl.arange(0, BLOCK_M)
    mask_m = offs_m < M
    x = tl.load(x_ptr + row * M + offs_m, mask=mask_m, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    exp = tl.exp(x - x_max)
    denom = tl.sum(exp, axis=0)
    y = exp / denom
    # tril: keep where col <= row
    y = tl.where(offs_m <= row, y, 0.0)
    tl.store(out_ptr + row * M + offs_m, y, mask=mask_m)


@triton.jit
def _sum_kernel(x_ptr, out_ptr,
                A, B, C,
                SUM_DIM,
                BLOCK: tl.constexpr):
    # x shape: (A, B, C); sum over dim SUM_DIM -> (A, C) if SUM_DIM==1
    # We handle the general case where SUM_DIM is the middle dim.
    pid = tl.program_id(0)
    # output shape (A, C), index = a * C + c
    a = pid // C
    c = pid % C
    offs = tl.arange(0, BLOCK)
    mask = offs < B
    if SUM_DIM == 1:
        ptrs = x_ptr + a * B * C + offs * C + c
        vals = tl.load(ptrs, mask=mask, other=0.0)
        s = tl.sum(vals, axis=0)
        tl.store(out_ptr + a * C + c, s)


class ModelNew(torch.nn.Module):
    def __init__(self, num_dims):
        super().__init__()
        self.num_dims = num_dims

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        # sum over self.num_dims
        sd = self.num_dims
        if sd == 1:
            A, B, C = shape[0], shape[1], shape[2]
            out_sum = torch.empty((A, C), dtype=x.dtype, device=x.device)
            BLOCK = 64
            _sum_kernel[(A * C,)](x, out_sum, A, B, C, sd, BLOCK=BLOCK)
            N, M = A, C
        else:
            # fallback: use torch for sum then triton for softmax+tril
            out_sum = torch.sum(x, dim=sd).contiguous()
            N, M = out_sum.shape[0], out_sum.shape[1]

        out = torch.empty((N, M), dtype=out_sum.dtype, device=out_sum.device)
        BLOCK_M = 64
        _sum_softmax_tril_kernel[(N,)](out_sum, out, N, M, sd,
                                       BLOCK_N=BLOCK_M, BLOCK_M=BLOCK_M)
        return out
