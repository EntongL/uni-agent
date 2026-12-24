import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_fc1_relu_softmax_hardtanh_fc2(x_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, out_ptr,
                                         M, K,
                                         N1: tl.constexpr, N2: tl.constexpr,
                                         BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr):
    # One program per output row (M).  N1 and N2 are small, so the whole
    # [BLOCK_K, N1] intermediate and [BLOCK_K, N2] weight tile fit in one
    # program and the full fc1 -> relu -> softmax -> hardtanh -> fc2 pipeline
    # runs in a single kernel launch.  The matmuls are done with explicit
    # fp32 reductions (matching the reference fp32 Linear); the softmax is
    # carried in fp64 for stability before being cast back to fp32.
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = offs_m < M

    offs_n1 = tl.arange(0, N1)
    offs_n2 = tl.arange(0, N2)
    offs_k = tl.arange(0, BLOCK_K)

    # ---- fc1: z1[m, n1] = sum_k x[m, k] * w1[n1, k] + b1[n1] (fp32) ----
    z1 = tl.zeros((BLOCK_M, N1), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        a_ptrs = x_ptr + offs_m[:, None] * K + (k0 + offs_k[None, :])
        a = tl.load(a_ptrs, mask=m_mask[:, None], other=0.0)
        b_ptrs = w1_ptr + offs_n1[None, :] * K + (k0 + offs_k[:, None])
        b = tl.load(b_ptrs)
        z1 += tl.sum(a[:, :, None] * b[None, :, :], axis=1)
    b1 = tl.load(b1_ptr + offs_n1)
    z1 = z1 + b1[None, :]

    # ---- relu ----
    z1 = tl.maximum(z1, 0.0)

    # ---- softmax over n1 (fp64 for stability) ----
    z1_64 = z1.to(tl.float64)
    mx = tl.max(z1_64, axis=1)
    e = tl.exp(z1_64 - mx[:, None])
    s = tl.sum(e, axis=1)
    y = e / s[:, None]
    y = y.to(tl.float32)

    # ---- hardtanh ----
    y = tl.minimum(tl.maximum(y, -1.0), 1.0)

    # ---- fc2: out[m, n2] = sum_n1 y[m, n1] * w2[n2, n1] + b2[n2] (fp32) ----
    w2 = tl.load(w2_ptr + offs_n2[:, None] * N1 + offs_n1[None, :])
    out = tl.sum(y[:, None, :] * w2[None, :, :], axis=2)
    b2 = tl.load(b2_ptr + offs_n2)
    out = out + b2[None, :]

    out_ptrs = out_ptr + offs_m[:, None] * N2 + offs_n2[None, :]
    tl.store(out_ptrs, out.to(out_ptr.dtype.element_ty), mask=m_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        M, K = x.shape
        N1 = self.fc1.out_features
        N2 = self.fc2.out_features

        w1 = self.fc1.weight
        b1 = self.fc1.bias
        w2 = self.fc2.weight
        b2 = self.fc2.bias

        out = torch.empty((M, N2), device=x.device, dtype=x.dtype)
        _fused_fc1_relu_softmax_hardtanh_fc2[(triton.cdiv(M, 16),)](
            x, w1, b1, w2, b2, out,
            M, K, N1, N2,
            BLOCK_M=16, BLOCK_K=64,
        )
        return out
