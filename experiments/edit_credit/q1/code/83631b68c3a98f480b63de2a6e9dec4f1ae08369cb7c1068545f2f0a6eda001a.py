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
    stride_om, stride_oo,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    # addmm result: y[m, n] = bias[n] + sum_k x[m, k] * w[n, k]   (m in [0,M), n in [0,N))
    # pool over n (hidden dim, length N) into O bins:
    #   out[m, o] = mean_{n in [o*N//O, (o+1)*N//O)} y[m, n]
    # Output shape: (M, O)
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < M
    for o in tl.range(0, O):
        start = o * N // O
        end = (o + 1) * N // O
        cnt = end - start
        acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
        bias_acc = 0.0
        for n0 in range(start, end, BLOCK_N):
            offs_n = n0 + tl.arange(0, BLOCK_N)
            mask_n = offs_n < end
            b = tl.load(w_ptr + offs_n[None, :] * stride_wn + tl.arange(0, BLOCK_K)[:, None] * stride_wk,
                        mask=mask_n[None, :] & (tl.arange(0, BLOCK_K)[:, None] < K), other=0.0)
            a = tl.load(x_ptr + offs_m[:, None] * stride_xm + tl.arange(0, BLOCK_K)[None, :] * stride_xk,
                        mask=mask_m[:, None] & (tl.arange(0, BLOCK_K)[None, :] < K), other=0.0)
            prod = tl.dot(a, b)  # (BLOCK_M, BLOCK_N)
            acc += tl.sum(tl.where(mask_n[None, :], prod, 0.0), axis=1)
            bias = tl.load(bias_ptr + offs_n, mask=mask_n, other=0.0)
            bias_acc += tl.sum(bias.to(tl.float32), axis=0)
        res = acc / cnt + bias_acc / cnt
        tl.store(out_ptr + offs_m * stride_om + o * stride_oo,
                 res.to(out_ptr.dtype.element_ty), mask=mask_m)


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
        O = min(self.output_size, N)
        res = torch.empty((M, O), device=x.device, dtype=x.dtype)
        BM, BN, BK = 32, 32, 32
        grid = (triton.cdiv(M, BM),)
        _addmm_pool_kernel[grid](
            x, w, bias, res, M, N, K, O,
            x.stride(0), x.stride(1),
            w.stride(0), w.stride(1),
            res.stride(0), res.stride(1),
            BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK,
        )
        return res
