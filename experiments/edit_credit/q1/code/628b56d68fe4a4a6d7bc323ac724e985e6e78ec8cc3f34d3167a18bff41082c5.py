import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _addmm_pool_kernel(
    x_ptr, w_ptr, bias_ptr, out_ptr,
    M, N, K, O,
    stride_xm, stride_xk,
    stride_wn, stride_wk,
    stride_om, stride_ot,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_n = tl.program_id(0)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for m0 in range(0, M, BLOCK_M):
        offs_m = m0 + tl.arange(0, BLOCK_M)
        mask_m = offs_m < M
        a = tl.load(x_ptr + offs_m[:, None] * stride_xm + tl.arange(0, BLOCK_K)[None, :] * stride_xk,
                    mask=mask_m[:, None] & (tl.arange(0, BLOCK_K)[None, :] < K), other=0.0)
        b = tl.load(w_ptr + offs_n[None, :] * stride_wn + tl.arange(0, BLOCK_K)[:, None] * stride_wk,
                    mask=mask_n[None, :] & (tl.arange(0, BLOCK_K)[:, None] < K), other=0.0)
        prod = tl.dot(a, b)
        for t in tl.range(0, O):
            start = t * M // O
            end = (t + 1) * M // O
            inbin = (offs_m >= start) & (offs_m < end) & mask_m
            acc += tl.sum(tl.where(inbin[:, None], prod, 0.0), axis=0)
    bias = tl.load(bias_ptr + offs_n, mask=mask_n, other=0.0)
    acc += bias
    for t in tl.range(0, O):
        start = t * M // O
        end = (t + 1) * M // O
        cnt = end - start
        tl.store(out_ptr + offs_n * stride_om + t * stride_ot,
                 (acc / cnt).to(out_ptr.dtype.element_ty), mask=mask_n)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, pool_kernel_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.pool_kernel_size = pool_kernel_size
        self.weight = nn.Parameter(torch.randn(hidden_size, input_size))
        self.bias = nn.Parameter(torch.randn(hidden_size))
        self.adaptive_avg_pool = nn.AdaptiveAvgPool1d(output_size)

    def forward(self, x, mat):
        x = x.contiguous()
        w = self.weight.contiguous()
        bias = self.bias.contiguous()
        M, K = x.shape
        N = w.shape[0]
        # Determine the exact pooled output length by running the reference
        # AdaptiveAvgPool1d on a probe of length M, matching the reference op.
        probe = torch.empty((1, 1, M), device=x.device, dtype=x.dtype)
        O = self.adaptive_avg_pool(probe).shape[-1]
        res = torch.empty((N, O), device=x.device, dtype=x.dtype)
        BN, BK = 32, 32
        BM = 32
        grid = (triton.cdiv(N, BN),)
        _addmm_pool_kernel[grid](
            x, w, bias, res, M, N, K, O,
            x.stride(0), x.stride(1),
            w.stride(0), w.stride(1),
            res.stride(0), res.stride(1),
            BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK,
        )
        return res
