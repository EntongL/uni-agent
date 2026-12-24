import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sg_linear_kernel(
    x_ptr,          # [M, N] fp32 input (post-sigmoid handled inline on raw x)
    w_ptr,          # [N, N] fp32 weight (row-major, weight[k, in])
    lb_ptr,         # [N] fp32 linear bias
    eb_ptr,         # [N] fp32 extra bias (self.bias)
    out_ptr,        # [M, N] fp32 output
    M, N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k in tl.range(0, N, BLOCK_K):
        offs_k = k + tl.arange(0, BLOCK_K)
        # x[offs_m, offs_k]
        x_ptrs = x_ptr + offs_m[:, None] * N + offs_k[None, :]
        x_mask = (mask_m[:, None]) & (offs_k[None, :] < N)
        xv = tl.load(x_ptrs, mask=x_mask, other=0.0)
        # sigmoid inline
        xv = tl.sigmoid(xv)
        # w[offs_k, offs_n]
        w_ptrs = w_ptr + offs_k[:, None] * N + offs_n[None, :]
        w_mask = (offs_k[:, None] < N) & (mask_n[None, :])
        wv = tl.load(w_ptrs, mask=w_mask, other=0.0)
        acc += tl.dot(xv, wv)

    # add linear bias + extra bias
    lb = tl.load(lb_ptr + offs_n, mask=mask_n, other=0.0)
    eb = tl.load(eb_ptr + offs_n, mask=mask_n, other=0.0)
    acc = acc + lb[None, :] + eb[None, :]

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    out_mask = mask_m[:, None] & mask_n[None, :]
    tl.store(out_ptrs, acc, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, bias_shape):
        super().__init__()
        self.input_size = input_size
        self.sigmoid = nn.Sigmoid()
        self.linear = nn.Linear(input_size, input_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        x2d = x.reshape(-1, N)
        M2 = x2d.shape[0]

        w = self.linear.weight  # [N, N]
        lb = self.linear.bias   # [N]
        eb = self.bias          # [N]

        out = torch.empty((M2, N), device=x.device, dtype=torch.float32)

        BLOCK_M = 16
        BLOCK_N = 16
        BLOCK_K = 16

        grid = (triton.cdiv(M2, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _sg_linear_kernel[grid](
            x2d, w, lb, eb, out,
            M2, N,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out.reshape(*x.shape)
