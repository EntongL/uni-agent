import torch
import triton
import triton.language as tl


# SELU constants (must be constexpr globals for the Triton JIT).
_SCALE: tl.constexpr = 1.0507009873554804934193349852946
_ALPHA: tl.constexpr = 1.6732632423543772840177697317666
_LOG2E: tl.constexpr = 1.4426950408889634


@triton.jit
def _fused_kernel(
    X, W1, B1, W2, B2, HBUF, OUT,
    M, H, K, N,
    sxm, sxk,
    swn, swk,
    s2n, s2k,
    som, son,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # Single launch. Each program computes a BLOCK_M x BLOCK_N tile of the
    # final output (M x N), running the whole fc1 -> SELU -> Threshold -> fc2
    # pipeline. Inputs are fp32 so tl.dot accumulates in fp32 and matches the
    # reference fp32 accuracy. The hidden activation is materialised into a
    # global scratch buffer HBUF (M x H) in the first pass and read back in
    # the second pass.
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = offs_m < M
    n_mask = offs_n < N

    # ---- Pass A: h = SELU(Threshold(fc1(X)))  -> store into HBUF (M x H) ----
    for h0 in range(0, H, BLOCK_N):
        offs_h = h0 + tl.arange(0, BLOCK_N)
        h_mask = offs_h < H
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            k_mask = offs_k < K
            a_ptrs = X + offs_m[:, None] * sxm + offs_k[None, :] * sxk
            a = tl.load(a_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0).to(tl.float32)
            b_ptrs = W1 + offs_h[None, :] * swn + offs_k[:, None] * swk
            b = tl.load(b_ptrs, mask=h_mask[None, :] & k_mask[:, None], other=0.0).to(tl.float32)
            acc = tl.dot(a, b, acc)
        bias1 = tl.load(B1 + offs_h, mask=h_mask, other=0.0).to(tl.float32)
        acc = acc + bias1[None, :]
        # SELU
        ex = tl.math.exp2(acc * _LOG2E)
        y_pos = _SCALE * acc
        y_neg = _SCALE * (_ALPHA * ex - 1.0)
        act = tl.where(acc > 0, y_pos, y_neg)
        # Threshold(0.0, 0.0): clamp negatives to 0
        act = tl.where(act > 0, act, 0.0)
        h_ptrs = HBUF + offs_m[:, None] * H + offs_h[None, :]
        tl.store(h_ptrs, act.to(OUT.dtype.element_ty),
                 mask=m_mask[:, None] & h_mask[None, :])

    # ---- Pass B: out = h @ W2^T + B2  (M x N) ----
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, H, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        k_mask = offs_k < H
        a_ptrs = HBUF + offs_m[:, None] * H + offs_k[None, :]
        a = tl.load(a_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0).to(tl.float32)
        b_ptrs = W2 + offs_n[None, :] * s2n + offs_k[:, None] * s2k
        b = tl.load(b_ptrs, mask=n_mask[None, :] & k_mask[:, None], other=0.0).to(tl.float32)
        acc = tl.dot(a, b, acc)

    bias2 = tl.load(B2 + offs_n, mask=n_mask, other=0.0).to(tl.float32)
    acc = acc + bias2[None, :]

    out_ptrs = OUT + offs_m[:, None] * som + offs_n[None, :] * son
    tl.store(out_ptrs, acc.to(OUT.dtype.element_ty),
             mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        # Match reference parameter names/shapes for weight initialization.
        self.fc1 = torch.nn.Linear(input_size, hidden_size)
        self.fc2 = torch.nn.Linear(hidden_size, output_size)

    def forward(self, x):
        M, K = x.shape
        H = self.hidden_size
        N = self.output_size
        dev = x.device

        # Use fp32 throughout so the tl.dot GEMMs accumulate in fp32 and match
        # the reference fp32 accuracy under the strict tolerance.
        x = x.to(torch.float32)
        w1 = self.fc1.weight.to(torch.float32)
        b1 = self.fc1.bias.to(torch.float32)
        w2 = self.fc2.weight.to(torch.float32)
        b2 = self.fc2.bias.to(torch.float32)

        hbuf = torch.empty((M, H), dtype=torch.float32, device=dev)
        out = torch.empty((M, N), dtype=torch.float32, device=dev)
        BLOCK_M = 16
        BLOCK_N = 16
        BLOCK_K = 16
        grid = (triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N),)
        _fused_kernel[grid](
            x,
            w1, b1,
            w2, b2,
            hbuf,
            out,
            M, H, K, N,
            x.stride(0), x.stride(1),
            w1.stride(0), w1.stride(1),
            w2.stride(0), w2.stride(1),
            out.stride(0), out.stride(1),
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
            num_warps=4,
        )
        return out
