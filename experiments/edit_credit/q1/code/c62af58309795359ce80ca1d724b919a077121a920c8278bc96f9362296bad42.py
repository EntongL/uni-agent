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
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BLOCK_N)
    m = pid // num_n
    pid_n = pid % num_n

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    n_mask = offs_n < N

    x_row = x_ptr + m * stride_xm
    w_col = w_ptr + offs_n * stride_wn

    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        x = tl.load(x_row + offs_k * stride_xk,
                    mask=(offs_k < K), other=0.0).to(tl.float32)       # [BK]
        w = tl.load(w_col + offs_k[:, None] * stride_wk,
                    mask=n_mask[None, :], other=0.0).to(tl.float32)    # [BK, BN]
        acc += tl.sum(x[:, None] * w, axis=0)                          # [BN]
        x_row += BLOCK_K * stride_xk
        w_col += BLOCK_K * stride_wk

    acc = acc.to(tl.float16).to(tl.float32)
    bias = tl.load(b_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
    acc = acc + bias
    inner = 0.7978845608028654 * (acc + 0.044715 * acc * acc * acc)
    gelu = 0.5 * acc * (1.0 + tl.math.tanh(inner))
    gelu = gelu.to(tl.float16).to(tl.float32)

    sq_sum = tl.sum(gelu * gelu)
    denom = tl.sqrt(sq_sum)
    denom = tl.where(denom == 0, 1.0, denom)
    result = gelu / denom

    out_ptrs = out_ptr + (m * N) + offs_n
    tl.store(out_ptrs, result.to(out_ptr.dtype.element_ty), mask=n_mask)

    # debug: store the raw pre-normalization GELU for row 0
    if m == 0:
        tl.store(dbg_ptr + offs_n, gelu, mask=n_mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, embedding_dim, p):
        super().__init__()
        self.input_size = input_size
        self.embedding_dim = embedding_dim
        self.p = p
        self.linear = nn.Linear(input_size, embedding_dim)
        # deterministic init so weight/bias are known for debugging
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

        BLOCK_N = 64
        BLOCK_K = 16
        grid = (M * triton.cdiv(N, BLOCK_N),)
        _linear_gelu_kernel[grid](
            x, w, b, out, dbg,
            M, N, K,
            x.stride(0), x.stride(1),
            w.stride(0), w.stride(1),
            BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
            num_warps=4,
        )

        if torch.npu.is_available():
            try:
                xt = x.float().cpu()
                wt = w.float().cpu()
                bt = b.float().cpu()
                ref = torch.nn.functional.gelu((xt @ wt.T + bt))
                got = dbg.cpu().float()
                idx = torch.argmax(torch.abs(got - ref)).item()
                print("DBG idx", idx, "golden", ref[idx].item(),
                      "actual", got[idx].item(),
                      "ratio", (got[idx] / ref[idx]).item() if ref[idx] != 0 else "nan")
            except Exception as e:
                print("DBG err", e)
        return out
