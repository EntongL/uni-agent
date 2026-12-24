import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_gelu_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr, dbg_ptr,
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

    x_ptrs = x_ptr + (offs_m[:, None] * stride_xm) + (offs_k[None, :] * stride_xk)
    w_ptrs = w_ptr + (offs_n[:, None] * stride_wn) + (offs_k[None, :] * stride_wk)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        x = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0).to(tl.float16)
        w = tl.load(w_ptrs, mask=n_mask[None, :], other=0.0).to(tl.float16)
        acc += tl.dot(x, tl.trans(w))
        x_ptrs += BLOCK_K * stride_xk
        w_ptrs += BLOCK_K * stride_wk

    acc = acc.to(tl.float16).to(tl.float32)
    bias = tl.load(b_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
    acc = acc + bias[None, :]
    inner = 0.7978845608028654 * (acc + 0.044715 * acc * acc * acc)
    gelu = 0.5 * acc * (1.0 + tl.math.tanh(inner))
    gelu = gelu.to(tl.float16).to(tl.float32)

    sq_sum = tl.sum(gelu * gelu, axis=1)
    denom = tl.sqrt(sq_sum)
    denom = tl.where(denom == 0, 1.0, denom)
    result = gelu / denom[:, None]

    out_ptrs = out_ptr + (offs_m[:, None] * N) + offs_n[None, :]
    tl.store(out_ptrs, result.to(out_ptr.dtype.element_ty),
             mask=m_mask[:, None] & n_mask[None, :])

    # debug: store raw pre-normalization GELU for row 0 (n tile 0 only)
    if pid_m == 0 and pid_n == 0:
        row0 = tl.sum(tl.where((offs_m == 0)[:, None], gelu, 0.0), axis=0)
        tl.store(dbg_ptr + offs_n, row0, mask=n_mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, embedding_dim, p):
        super().__init__()
        self.input_size = input_size
        self.embedding_dim = embedding_dim
        self.p = p
        self.linear = nn.Linear(input_size, embedding_dim)
        with torch.no_grad():
            self.linear.weight.copy_(torch.linspace(-0.5, 0.5,
                                                   self.linear.weight.numel()).reshape(self.linear.weight.shape))
            self.linear.bias.zero_()

    def forward(self, x):
        w = self.linear.weight
        b = self.linear.bias
        M = x.shape[0]
        N = self.embedding_dim
        K = self.input_size
        out = torch.empty((M, N), device=x.device, dtype=torch.float16)
        dbg = torch.zeros((N,), device=x.device, dtype=torch.float32)

        BLOCK_M = 16
        BLOCK_N = 32
        BLOCK_K = 32
        grid = (triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N),)
        _linear_gelu_kernel[grid](
            x, w, b, out, dbg,
            M, N, K,
            x.stride(0), x.stride(1),
            w.stride(0), w.stride(1),
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
            num_warps=4,
        )

        if torch.npu.is_available():
            try:
                xt = x.float().cpu()
                wt = w.float().cpu()
                bt = b.float().cpu()
                ref = torch.nn.functional.gelu((xt @ wt.T + bt))
                got = dbg.cpu().float()
                for idx in [0, 1, 2, 3, 63, 128, 255]:
                    print("DBG idx", idx, "golden", round(ref[idx].item(), 5),
                          "actual", round(got[idx].item(), 5))
            except Exception as e:
                print("DBG err", e)
        return out
