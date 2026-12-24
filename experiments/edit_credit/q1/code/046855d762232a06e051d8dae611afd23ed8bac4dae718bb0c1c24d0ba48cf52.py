import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_mlp_kernel(
    x_ptr,
    w1_ptr, b1_ptr,
    w2_ptr, b2_ptr,
    out_ptr,
    M, K, H,
    BM: tl.constexpr,
    BK: tl.constexpr,
    BH: tl.constexpr,
):
    pid_m = tl.program_id(0)
    m0 = pid_m * BM
    offs_m = m0 + tl.arange(0, BM)
    offs_k = tl.arange(0, BK)
    offs_h = tl.arange(0, BH)
    m_mask = offs_m < M

    # ---- Layer 1: h = x @ W1^T + b1  (W1 is [H, K]) ----
    acc1 = tl.zeros((BM, BH), dtype=x_ptr.dtype.element_ty)
    for k0 in range(0, K, BK):
        a = tl.load(x_ptr + offs_m[:, None] * K + (k0 + offs_k)[None, :],
                    mask=m_mask[:, None], other=0.0)
        b = tl.load(w1_ptr + offs_h[None, :] * K + (k0 + offs_k)[:, None])
        acc1 = tl.dot(a, b, acc1)
    b1 = tl.load(b1_ptr + offs_h)
    h = acc1 + b1[None, :]
    h = tl.math.tanh(h) * 0.5

    # ---- Layer 2: y = h @ W2^T + b2  (W2 is [1, H]) ----
    w2 = tl.load(w2_ptr + offs_h)  # [BH]
    w2t = tl.reshape(w2, (BH, 1))
    b2 = tl.load(b2_ptr + 0)
    acc2 = tl.dot(h, w2t)  # [BM, 1]
    y = tl.sum(acc2, 1) + b2  # [BM]

    tl.store(out_ptr + offs_m, y, mask=m_mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.input_layer = nn.Linear(input_size, hidden_size)
        self.output_layer = nn.Linear(hidden_size, 1)

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        H = self.hidden_size
        w1 = self.input_layer.weight
        b1 = self.input_layer.bias
        w2 = self.output_layer.weight
        b2 = self.output_layer.bias
        out = torch.empty((M, 1), device=x.device, dtype=x.dtype)

        BM = 16
        BK = 16
        BH = H  # H is a power of two
        grid = (triton.cdiv(M, BM),)
        _fused_mlp_kernel[grid](
            x, w1, b1, w2, b2, out,
            M, K, H,
            BM=BM, BK=BK, BH=BH,
        )
        return out
