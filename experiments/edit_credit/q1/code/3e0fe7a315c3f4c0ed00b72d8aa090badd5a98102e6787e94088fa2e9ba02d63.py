import torch
import triton
import triton.language as tl


def _cdiv(a, b):
    return (a + b - 1) // b


@triton.jit
def _fused_kernel(x_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, out_ptr,
                  M, N1, N2, K,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    num_n1 = tl.cdiv(N1, BN)
    num_n2 = tl.cdiv(N2, BN)
    num_n3 = tl.cdiv(N1 + N2, BN)
    num_m = tl.cdiv(M, BM)
    total = num_m * num_n3
    if pid >= total:
        return
    pid_m = pid // num_n3
    pid_n = pid % num_n3
    offs_m = pid_m * BM + tl.arange(0, BM)
    m_mask = offs_m < M

    # ---- linear1: x1 = x @ w1.T + b1 ----
    if pid_n < num_n1:
        offs_n1 = pid_n * BN + tl.arange(0, BN)
        n1_mask = offs_n1 < N1
        acc1 = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in range(0, K, BK):
            offs_k = k0 + tl.arange(0, BK)
            k_mask = offs_k < K
            xa = tl.load(x_ptr + offs_m[:, None] * K + offs_k[None, :],
                         mask=m_mask[:, None] & k_mask[None, :], other=0.0)
            w1 = tl.load(w1_ptr + offs_n1[:, None] * K + offs_k[None, :],
                         mask=n1_mask[:, None] & k_mask[None, :], other=0.0)
            acc1 += tl.dot(xa, tl.trans(w1))
        b1 = tl.load(b1_ptr + offs_n1, mask=n1_mask, other=0.0)
        x1 = (acc1 + b1[None, :]).to(x_ptr.dtype.element_ty)
        tl.store(out_ptr + offs_m[:, None] * (N1 + N2) + offs_n1[None, :],
                 x1 + x1, mask=m_mask[:, None] & n1_mask[None, :])

    # ---- linear2: x2 = x @ w2.T + b2 ----
    if (pid_n >= num_n1) and (pid_n < num_n1 + num_n2):
        offs_n2 = (pid_n - num_n1) * BN + tl.arange(0, BN)
        n2_mask = offs_n2 < N2
        acc2 = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in range(0, K, BK):
            offs_k = k0 + tl.arange(0, BK)
            k_mask = offs_k < K
            xb = tl.load(x_ptr + offs_m[:, None] * K + offs_k[None, :],
                         mask=m_mask[:, None] & k_mask[None, :], other=0.0)
            w2 = tl.load(w2_ptr + offs_n2[:, None] * K + offs_k[None, :],
                         mask=n2_mask[:, None] & k_mask[None, :], other=0.0)
            acc2 += tl.dot(xb, tl.trans(w2))
        b2 = tl.load(b2_ptr + offs_n2, mask=n2_mask, other=0.0)
        x2 = (acc2 + b2[None, :]).to(x_ptr.dtype.element_ty)
        tl.store(out_ptr + offs_m[:, None] * (N1 + N2) + (N1 + offs_n2)[None, :],
                 x2 + x2, mask=m_mask[:, None] & n2_mask[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, output_dim1, output_dim2, dim):
        super().__init__()
        self.linear1 = torch.nn.Linear(input_dim, output_dim1)
        self.linear2 = torch.nn.Linear(input_dim, output_dim2)
        self.dim = dim

    def forward(self, x):
        w1 = self.linear1.weight
        b1 = self.linear1.bias
        w2 = self.linear2.weight
        b2 = self.linear2.bias

        M, K = x.shape
        N1 = w1.shape[0]
        N2 = w2.shape[0]
        total_n = N1 + N2

        out = torch.empty((M, total_n), device=x.device, dtype=x.dtype)

        BM, BN, BK = 16, 16, 32
        num_m = _cdiv(M, BM)
        num_n1 = _cdiv(N1, BN)
        num_n2 = _cdiv(N2, BN)
        num_n3 = _cdiv(total_n, BN)
        grid = (num_m * max(num_n1, num_n2, num_n3),)
        _fused_kernel[grid](x, w1, b1, w2, b2, out,
                            M, N1, N2, K,
                            BM=BM, BN=BN, BK=BK)
        return out
