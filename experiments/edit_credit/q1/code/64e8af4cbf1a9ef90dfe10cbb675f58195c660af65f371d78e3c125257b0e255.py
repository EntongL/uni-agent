import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _addmm_kernel(
    x_ptr, w_ptr, bias_ptr, out_ptr,
    M, N, K,
    stride_xm, stride_xk,
    stride_wn, stride_wk,
    stride_om, stride_on,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mask_k = offs_k < K
        a = tl.load(x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
                    mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        b = tl.load(w_ptr + offs_n[None, :] * stride_wn + offs_k[:, None] * stride_wk,
                    mask=mask_n[None, :] & mask_k[:, None], other=0.0)
        acc += tl.dot(a, b)
    bias = tl.load(bias_ptr + offs_n, mask=mask_n, other=0.0)
    acc += bias[None, :].to(tl.float32)
    tl.store(out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
             acc.to(out_ptr.dtype.element_ty),
             mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _avgpool1d_kernel(
    x_ptr, out_ptr,
    T, O,
    stride_xm, stride_xt,
    stride_om, stride_ot,
    BLOCK_M: tl.constexpr, BLOCK_T: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_o = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < T
    start = pid_o * T // O
    end = (pid_o + 1) * T // O
    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    count = 0
    for t0 in range(start, end, BLOCK_T):
        offs_t = t0 + tl.arange(0, BLOCK_T)
        mask_t = offs_t < end
        vals = tl.load(x_ptr + offs_m[:, None] * stride_xm + offs_t[None, :] * stride_xt,
                       mask=mask_m[:, None] & mask_t[None, :], other=0.0)
        acc += tl.sum(vals.to(tl.float32), axis=1)
        count += tl.sum(mask_t.to(tl.int32), axis=0)
    res = acc / count.to(tl.float32)
    tl.store(out_ptr + offs_m * stride_om + pid_o * stride_ot,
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
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BM, BN, BK = 64, 64, 32
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _addmm_kernel[grid](
            x, w, bias, out, M, N, K,
            x.stride(0), x.stride(1),
            w.stride(0), w.stride(1),
            out.stride(0), out.stride(1),
            BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK,
        )
        O = self.output_size
        res = torch.empty((N, O), device=x.device, dtype=x.dtype)
        grid2 = (triton.cdiv(N, 64), O)
        _avgpool1d_kernel[grid2](
            out, res, M, O,
            out.stride(0), out.stride(1),
            res.stride(0), res.stride(1),
            BLOCK_M=64, BLOCK_T=64,
        )
        return res
