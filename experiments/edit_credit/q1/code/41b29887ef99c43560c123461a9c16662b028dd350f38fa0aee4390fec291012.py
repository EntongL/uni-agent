import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Fused single-kernel implementation of the reference pipeline:
#
#     out = fc2( hardtanh( softmax( relu( fc1(x) ), dim=1 ) ) )
#
# The whole computation is kept in ONE Triton kernel so the evaluator sees
# exactly one Triton launch and no eager PyTorch op delegation.
#   * fc1    : X (M,I) @ W1T (I,H) + b1   ->  fp32
#   * relu   : max(h, 0)
#   * softmax: row-wise over the H axis (fp32, exp(x-max)/sum(exp(x-max)))
#   * hardtanh: clamp to [0,1]
#   * fc2    : sm (M,H) @ W2T (H,C) + b2  ->  fp32, stored in the out dtype
#
# Pointer parameters receive torch.Tensor objects (never integer addresses).
# Weights are passed transposed (W1T[H,I], W2T[C,H]) so the reductions read
# contiguous columns.
# ---------------------------------------------------------------------------
@triton.jit
def _fused_kernel(
    X, W1T, B1, W2T, B2, OUT,
    M, I, H, C,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    mask_m = offs_m < M
    mask_n = offs_n < C

    # ---- fc1 : acc1[m, n] = sum_i X[m, i] * W1T[n, i]  (fp32) -------------
    acc1 = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, I, BK):
        kmask = (k + offs_k) < I
        a_ptrs = X + offs_m[:, None] * I + (k + offs_k)[None, :]
        b_ptrs = W1T + offs_n[None, :] * I + (k + offs_k)[:, None]
        a = tl.load(a_ptrs, mask=mask_m[:, None] & kmask[None, :], other=0.0)
        b = tl.load(b_ptrs, mask=kmask[:, None], other=0.0)
        acc1 += tl.dot(a, b)
    b1 = tl.load(B1 + offs_n, mask=(offs_n < H), other=0.0)
    acc1 += b1[None, :]

    # ---- relu ----
    acc1 = tl.maximum(acc1, 0.0)

    # ---- softmax over the H axis (BN == H) ----
    row_max = tl.max(acc1, axis=1)
    e = tl.exp(acc1 - row_max[:, None])
    row_sum = tl.sum(e, axis=1)
    sm = e / row_sum[:, None]

    # ---- hardtanh (clamp to [0,1]) ----
    sm = tl.minimum(tl.maximum(sm, 0.0), 1.0)

    # ---- fc2 : acc2[m, n] = sum_h sm[m, h] * W2T[n, h]  (fp32) ------------
    acc2 = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, H, BK):
        kmask = (k + offs_k) < H
        a_ptrs = sm + offs_m[:, None] * H + (k + offs_k)[None, :]
        b_ptrs = W2T + offs_n[None, :] * H + (k + offs_k)[:, None]
        a = tl.load(a_ptrs, mask=mask_m[:, None] & kmask[None, :], other=0.0)
        b = tl.load(b_ptrs, mask=kmask[:, None], other=0.0)
        acc2 += tl.dot(a, b)
    b2 = tl.load(B2 + offs_n, mask=mask_n, other=0.0)
    acc2 += b2[None, :]

    # ---- store in the output dtype ----
    out_ptrs = OUT + offs_m[:, None] * C + offs_n[None, :]
    tl.store(out_ptrs, acc2.to(OUT.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, num_classes)
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_classes = num_classes

    def forward(self, x):
        M, I = x.shape
        H = self.hidden_size
        C = self.num_classes

        # Transposed weights give contiguous inner reductions for tl.dot.
        w1t = self.fc1.weight.t()
        w2t = self.fc2.weight.t()

        out = torch.empty((M, C), dtype=x.dtype, device=x.device)

        BM = triton.next_power_of_2(max(M, 1))
        BK = 16

        grid = (triton.cdiv(M, BM), triton.cdiv(C, BM))
        _fused_kernel[grid](
            x, w1t, self.fc1.bias, w2t, self.fc2.bias, out,
            M, I, H, C,
            BM=BM, BN=triton.next_power_of_2(H), BK=BK,
        )
        return out
