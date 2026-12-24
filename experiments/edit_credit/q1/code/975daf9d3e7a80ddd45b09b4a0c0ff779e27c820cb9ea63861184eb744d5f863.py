import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_kernel(
    x1_ptr, x2_ptr, w_ptr, b_ptr, out_ptr,
    N, M, IN_F, HAS_BIAS,
    BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)

    n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)

    n_mask = n < N
    m_mask = m < M

    # Each output row (n, m) corresponds to combined = [x1[n], x2[m]]
    x1v = tl.load(x1_ptr + n, mask=n_mask, other=0.0)
    x2v = tl.load(x2_ptr + m, mask=m_mask, other=0.0)

    acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
    for k in range(IN_F):
        if k == 0:
            w = tl.load(w_ptr + m * IN_F + k, mask=m_mask, other=0.0)
            acc += x1v[:, None] * w[None, :]
        elif k == 1:
            w = tl.load(w_ptr + m * IN_F + k, mask=m_mask, other=0.0)
            acc += x2v[None, :] * w[:, None]

    if HAS_BIAS:
        bias = tl.load(b_ptr + m, mask=m_mask, other=0.0)
        bias = tl.reshape(bias, (1, BLOCK_M))
        acc += bias

    out = acc.to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + n[:, None] * M + m[None, :], out,
             mask=n_mask[:, None] & m_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_bool):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bias_bool = bias_bool
        self.linear = nn.Linear(in_features, out_features, bias=bias_bool)

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        N = x1.numel()
        M = self.out_features
        out = torch.empty((N, M), device=x1.device, dtype=x1.dtype)
        weight = self.linear.weight
        bias = self.linear.bias

        BLOCK_N = 32
        BLOCK_M = 16
        grid = (triton.cdiv(N, BLOCK_N), triton.cdiv(M, BLOCK_M))
        _linear_kernel[grid](
            x1, x2, weight, bias, out,
            N, M, self.in_features, 1 if self.bias_bool else 0,
            BLOCK_N=BLOCK_N, BLOCK_M=BLOCK_M,
        )
        return out
