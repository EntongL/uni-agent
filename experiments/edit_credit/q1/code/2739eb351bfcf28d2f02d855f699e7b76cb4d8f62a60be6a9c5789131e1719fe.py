import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(x_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, out_ptr,
                  M, N, K, C,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                  BK2: tl.constexpr):
    pid_m = tl.program_id(0)

    offs_m = pid_m * BM + tl.arange(0, BM)
    m_mask = offs_m < M

    # ---- fc1 + relu: h[m, n] = relu(x[m, :] . w1[n, :] + b1[n]) ----
    offs_n = tl.arange(0, BN)
    n_mask = offs_n < N
    offs_k = tl.arange(0, BK)

    x_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    w1_ptrs = w1_ptr + offs_n[None, :] * K + offs_k[:, None]

    h = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        xa = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0)
        wa = tl.load(w1_ptrs, mask=n_mask[None, :], other=0.0)
        h += tl.dot(xa, wa)
        x_ptrs += BK
        w1_ptrs += BK

    b1 = tl.load(b1_ptr + offs_n, mask=n_mask, other=0.0)
    h = h + b1[None, :]
    h = tl.maximum(h, 0.0)

    # ---- rowwise softmax over N, then hardtanh -> s[m, n] ----
    row_max = tl.max(h, axis=1)
    e = tl.exp(h - row_max[:, None])
    denom = tl.sum(e, axis=1)
    s = e / denom[:, None]
    s = tl.minimum(tl.maximum(s, -1.0), 1.0)

    # ---- materialize s in shared memory so it can be tiled ----
    s_sh = tl.inline_asm_elementwise(
        asm="mov.b32 $0, $1;",
        constraints="=r,r",
        args=[s],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )

    # ---- fc2: out[m, c] = s[m, :] . w2[c, :] + b2[c] ----
    offs_c = tl.arange(0, 16)
    c_mask = offs_c < C
    offs_k2 = tl.arange(0, BK2)

    s_ptrs = s_sh + offs_m[:, None] * N + offs_k2[None, :]
    w2_ptrs = w2_ptr + offs_c[None, :] * N + offs_k2[:, None]

    acc2 = tl.zeros((BM, 16), dtype=tl.float32)
    for _ in range(0, N, BK2):
        sa = tl.load(s_ptrs, mask=m_mask[:, None], other=0.0)
        w2a = tl.load(w2_ptrs, mask=c_mask[None, :], other=0.0)
        acc2 += tl.dot(sa, w2a)
        s_ptrs += BK2
        w2_ptrs += BK2

    b2 = tl.load(b2_ptr + offs_c, mask=c_mask, other=0.0)
    acc2 = acc2 + b2[None, :]

    out_ptrs = out_ptr + offs_m[:, None] * C + offs_c[None, :]
    tl.store(out_ptrs, acc2, mask=m_mask[:, None] & c_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, num_classes)
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_classes = num_classes

    def forward(self, x):
        M = x.shape[0]
        K = self.input_size
        N = self.hidden_size
        C = self.num_classes

        x = x.contiguous()
        out = torch.empty((M, C), device=x.device, dtype=x.dtype)

        BM = 16
        BN = 512
        BK = 64
        BK2 = 64

        grid = (triton.cdiv(M, BM),)
        _fused_kernel[grid](x, self.fc1.weight, self.fc1.bias,
                            self.fc2.weight, self.fc2.bias, out,
                            M, N, K, C,
                            BM=BM, BN=BN, BK=BK, BK2=BK2)
        return out
