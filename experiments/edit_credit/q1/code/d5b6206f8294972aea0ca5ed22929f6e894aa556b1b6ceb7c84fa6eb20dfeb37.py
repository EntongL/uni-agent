import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_silu_hardtanh_bias_kernel(
    x_ptr, w_ptr, b_ptr, bias_ptr, out_ptr,
    N, M,
    BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = offs_n < N
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for m_start in range(0, M, BLOCK_M):
        offs_m = m_start + tl.arange(0, BLOCK_M)
        m_mask = offs_m < M
        x = tl.load(x_ptr + offs_m, mask=m_mask, other=0.0).to(tl.float32)
        # w row for each output n: w[n, m]
        w = tl.load(w_ptr + offs_n[:, None] * M + offs_m[None, :],
                    mask=n_mask[:, None] & m_mask[None, :], other=0.0).to(tl.float32)
        acc += tl.sum(w * x[None, :], axis=1)
    # SiLU
    acc = acc * tl.sigmoid(acc)
    # hardtanh
    acc = tl.minimum(tl.maximum(acc, -1.0), 1.0)
    # add bias
    bias = tl.load(bias_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
    acc = acc + bias
    tl.store(out_ptr + offs_n, acc.to(out_ptr.dtype.element_ty), mask=n_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)
        self.activation = nn.SiLU()
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        w = self.linear.weight
        b = self.linear.bias
        out = torch.empty((self.out_features,), dtype=torch.float32, device=x.device)
        BLOCK_N = 32
        BLOCK_M = 128
        grid = (triton.cdiv(self.out_features, BLOCK_N),)
        _linear_silu_hardtanh_bias_kernel[grid](
            x, w, b, self.bias, out,
            self.out_features, self.in_features,
            BLOCK_N=BLOCK_N, BLOCK_M=BLOCK_M,
        )
        return out
