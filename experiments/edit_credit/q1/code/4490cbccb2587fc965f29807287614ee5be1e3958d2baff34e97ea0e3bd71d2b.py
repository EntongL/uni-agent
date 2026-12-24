import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_kernel(X, W, B, Out, M, N, K,
                   stride_xm, stride_xk,
                   stride_wn, stride_wk,
                   stride_om, stride_on,
                   BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        kmask = (k + offs_k) < K
        x_ptrs = X + (offs_m[:, None] * stride_xm) + (k + offs_k)[None, :] * stride_xk
        w_ptrs = W + offs_n[None, :] * stride_wn + (k + offs_k)[:, None] * stride_wk
        x = tl.load(x_ptrs, mask=mask_m[:, None] & kmask[None, :], other=0.0)
        w = tl.load(w_ptrs, mask=mask_n[None, :] & kmask[:, None], other=0.0)
        acc += tl.dot(x, w)

    b_ptrs = B + offs_n
    b = tl.load(b_ptrs, mask=mask_n, other=0.0).to(tl.float32)
    acc += b[None, :]

    o_ptrs = Out + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
    tl.store(o_ptrs, acc.to(Out.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _act_kernel(X, Out, numel, exponent, min_value,
                BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for base in range(pid * BLOCK, numel, nprog * BLOCK):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < numel
        x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
        x = tl.maximum(x, min_value)
        x = tl.exp(exponent * tl.log(x))
        tl.store(Out + offs, x.to(Out.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, exponent, min_value):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.exponent = exponent
        self.min_value = min_value
        self._weight_init = None
        self._bias_init = None

    def _ensure_params(self, device):
        if self._weight_init is None or self._weight_init.device != device:
            self._weight_init = torch.empty(
                self.out_features, self.in_features, dtype=torch.float32, device=device)
            self._bias_init = torch.empty(
                self.out_features, dtype=torch.float32, device=device)
            nn.init.kaiming_uniform_(self._weight_init, a=5 ** 0.5)
            bound = (1.0 / self.in_features) ** 0.5
            nn.init.uniform_(self._bias_init, -bound, bound)

    def forward(self, x):
        x = x.contiguous()
        self._ensure_params(x.device)
        weight = self._weight_init
        bias = self._bias_init
        M, K = x.shape
        N = self.out_features
        out = torch.empty(M, N, device=x.device, dtype=x.dtype)
        BLOCK_M, BLOCK_N, BLOCK_K = 64, 64, 32
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _linear_kernel[grid](
            x, weight, bias, out, M, N, K,
            x.stride(0), x.stride(1),
            weight.stride(0), weight.stride(1),
            out.stride(0), out.stride(1),
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        act = torch.empty_like(out)
        numel = out.numel()
        BLOCK = 1024
        _act_kernel[(256,)](
            out, act, numel, self.exponent, self.min_value,
            BLOCK=BLOCK,
        )
        return act
