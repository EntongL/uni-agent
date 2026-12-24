import torch
import triton
import triton.language as tl


@triton.jit
def _fused_linear_selu_relu_linear(
    X, W1, B1, W2, B2, Out,
    M, K1, H, N2,
    stride_xm,
    stride_w1h,
    stride_w2n,
    BLOCK_M: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_h = tl.arange(0, BLOCK_H)
    offs_n = tl.arange(0, BLOCK_N)
    m_mask = offs_m < M
    h_mask = offs_h < H
    n_mask = offs_n < N2

    # ---- fc1: h[m, h] = sum_k x[m, k] * w1[h, k] + b1[h] ----
    acc1 = tl.zeros((BLOCK_M, BLOCK_H), dtype=tl.float32)
    for k0 in range(0, K1, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        k_mask = offs_k < K1
        x = tl.load(
            X + (offs_m[:, None] * stride_xm + offs_k[None, :]),
            mask=m_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        w1 = tl.load(
            W1 + (offs_h[None, :] * stride_w1h + offs_k[:, None]),
            mask=h_mask[None, :] & k_mask[:, None],
            other=0.0,
        )
        acc1 = tl.dot(x, w1, acc1)

    b1 = tl.load(B1 + offs_h, mask=h_mask, other=0.0).to(tl.float32)
    acc1 = acc1 + b1[None, :]

    # ---- SELU ----
    alpha = 1.6732632423543772
    scale = 1.0507009873554805
    acc1 = tl.where(acc1 > 0, scale * acc1, alpha * (tl.exp(acc1) - 1))

    # ---- Threshold(0.0, 0.0) -> relu ----
    h = tl.maximum(acc1, 0.0)

    # ---- fc2: out[m, n] = sum_h h[m, h] * w2[n, h] + b2[n] ----
    w2 = tl.load(
        W2 + (offs_n[None, :] + offs_h[:, None] * stride_w2n),
        mask=n_mask[None, :] & h_mask[:, None],
        other=0.0,
    )
    acc2 = tl.dot(h, w2)
    b2 = tl.load(B2 + offs_n, mask=n_mask, other=0.0).to(tl.float32)
    acc2 = acc2 + b2[None, :]

    out_ptrs = Out + (offs_m[:, None] * N2 + offs_n[None, :])
    tl.store(out_ptrs, acc2.to(Out.dtype.element_ty), mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(ModelNew, self).__init__()
        self.fc1 = torch.nn.Linear(input_size, hidden_size)
        self.fc2 = torch.nn.Linear(hidden_size, output_size)
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        K1 = self.input_size
        H = self.hidden_size
        N2 = self.output_size

        w1 = self.fc1.weight.contiguous()
        b1 = self.fc1.bias.contiguous()
        w2 = self.fc2.weight.contiguous()
        b2 = self.fc2.bias.contiguous()

        out = torch.empty((M, N2), device=x.device, dtype=x.dtype)

        BLOCK_M = 16
        BLOCK_H = triton.next_power_of_2(H)
        BLOCK_N = triton.next_power_of_2(N2)
        BLOCK_K = 32

        grid = (triton.cdiv(M, BLOCK_M),)
        _fused_linear_selu_relu_linear[grid](
            x, w1, b1, w2, b2, out,
            M, K1, H, N2,
            x.stride(0),
            w1.stride(0),
            w2.stride(0),
            BLOCK_M=BLOCK_M,
            BLOCK_H=BLOCK_H,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
        )

        return out
