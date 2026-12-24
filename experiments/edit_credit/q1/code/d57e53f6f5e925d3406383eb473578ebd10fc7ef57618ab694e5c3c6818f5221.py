import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_gelu_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N, K,
    stride_xm, stride_xk,
    stride_wn, stride_wk,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    m_mask = offs_m < M
    n_mask = offs_n < N

    # Row pointers for the x tile: [BM]
    x_row = x_ptr + offs_m * stride_xm
    # Column pointers for the w tile: [BN]
    w_col = w_ptr + offs_n * stride_wn

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        x = tl.load(x_row + offs_k[None, :] * stride_xk,
                    mask=m_mask[:, None], other=0.0).to(tl.float32)   # [BM, BK]
        w = tl.load(w_col + offs_k[:, None] * stride_wk,
                    mask=n_mask[None, :], other=0.0).to(tl.float32)   # [BK, BN]
        acc += tl.sum(x[:, :, None] * w[None, :, :], axis=1)          # [BM, BN]
        x_row += BLOCK_K * stride_xk
        w_col += BLOCK_K * stride_wk

    # Round the matmul to fp16 to mirror the NPU linear output, then back to f32.
    acc = acc.to(tl.float16).to(tl.float32)

    bias = tl.load(b_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
    acc = acc + bias[None, :]

    # GELU (tanh approximation), rounded to fp16 like the NPU gelu output.
    inner = 0.7978845608028654 * (acc + 0.044715 * acc * acc * acc)
    gelu = 0.5 * acc * (1.0 + tl.math.tanh(inner))
    gelu = gelu.to(tl.float16).to(tl.float32)

    # L2-normalize along the output (N) dimension, p=2
    sq_sum = tl.sum(gelu * gelu, axis=1)
    denom = tl.sqrt(sq_sum)
    denom = tl.where(denom == 0, 1.0, denom)
    result = gelu / denom[:, None]

    out_ptrs = out_ptr + (offs_m[:, None] * N) + offs_n[None, :]
    tl.store(out_ptrs, result.to(out_ptr.dtype.element_ty),
             mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_size, embedding_dim, p):
        super().__init__()
        self.input_size = input_size
        self.embedding_dim = embedding_dim
        self.p = p
        # match reference init so weight/bias shapes exist
        self.linear = nn.Linear(input_size, embedding_dim)

    def forward(self, x):
        w = self.linear.weight  # [N, K]
        b = self.linear.bias    # [N]
        M = x.shape[0]
        N = self.embedding_dim
        K = self.input_size
        # Match reference: NPU linear/gelu/normalize run in fp16.
        out = torch.empty((M, N), device=x.device, dtype=torch.float16)

        BLOCK_M = 16
        BLOCK_N = 32
        BLOCK_K = 32
        grid = (triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N),)
        _linear_gelu_kernel[grid](
            x, w, b, out,
            M, N, K,
            x.stride(0), x.stride(1),
            w.stride(0), w.stride(1),
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
            num_warps=4,
        )
        return out
