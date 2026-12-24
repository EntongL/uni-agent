import torch
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(x_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, out_ptr,
                  M, N1, N2, K,
                  BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N1 + N2, BLOCK_N)
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    m_mask = offs_m < M
    n_mask = offs_n < (N1 + N2)

    in1 = offs_n < N1
    in2 = ~in1

    x_ptrs = x_ptr + (offs_m[:, None] * K) + offs_k[None, :]

    acc1 = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        x = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0)
        w1 = tl.load(w1_ptr + (offs_n[None, :] * K) + offs_k[:, None],
                     mask=in1[None, :], other=0.0)
        acc1 += tl.dot(x, w1)
        x_ptrs += BLOCK_K

    x_ptrs = x_ptr + (offs_m[:, None] * K) + offs_k[None, :]
    acc2 = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        x = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0)
        w2 = tl.load(w2_ptr + ((offs_n - N1)[None, :] * K) + offs_k[:, None],
                     mask=in2[None, :], other=0.0)
        acc2 += tl.dot(x, w2)
        x_ptrs += BLOCK_K

    bias1 = tl.load(b1_ptr + offs_n, mask=in1, other=0.0)
    bias2 = tl.load(b2_ptr + (offs_n - N1), mask=in2, other=0.0)

    val = tl.where(in1[None, :], acc1 + bias1[None, :],
                   acc2 + bias2[None, :])
    val = val * 2

    out_ptrs = out_ptr + (offs_m[:, None] * (N1 + N2)) + offs_n[None, :]
    tl.store(out_ptrs, val.to(out_ptr.dtype.element_ty),
             mask=m_mask[:, None] & n_mask[None, :])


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

        out = torch.empty((M, N1 + N2), device=x.device, dtype=x.dtype)

        BM, BN, BK = 16, 32, 32
        grid = (triton.cdiv(M, BM) * triton.cdiv(N1 + N2, BN),)
        _fused_kernel[grid](x, w1, b1, w2, b2, out, M, N1, N2, K,
                            BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK)
        return out
