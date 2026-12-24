import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(
    x_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, out_ptr,
    M, I, H, C,
    Hc: tl.constexpr, Cc: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_I: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_c = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    mask_m = offs_m < M
    mask_c = offs_c < C

    # ---- fc1: acc (BLOCK_M, Hc) = relu(x @ w1^T + b1) ----
    acc1 = tl.zeros((BLOCK_M, Hc), dtype=tl.float32)
    for i0 in range(0, I, BLOCK_I):
        offs_i = i0 + tl.arange(0, BLOCK_I)
        mask_i = offs_i < I
        x = tl.load(x_ptr + offs_m[:, None] * I + offs_i[None, :],
                    mask=mask_m[:, None] & mask_i[None, :], other=0.0)
        w1t = tl.load(w1_ptr + offs_i[:, None] * H + tl.arange(0, Hc)[None, :],
                      mask=mask_i[:, None], other=0.0)
        acc1 = tl.dot(x, w1t, acc1)

    offs_h = tl.arange(0, Hc)
    b1 = tl.load(b1_ptr + offs_h)
    h = tl.maximum(acc1 + b1[None, :], 0.0)

    # ---- softmax over hidden (axis=1), then hardtanh ----
    hmax = tl.max(h, axis=1)
    e = tl.exp(h - hmax[:, None])
    denom = tl.sum(e, axis=1)
    p = e / denom[:, None]
    p = tl.minimum(p, 1.0)

    # ---- fc2: out (BLOCK_M, BLOCK_C) = p @ w2^T + b2 ----
    # w2t (BLOCK_C, Hc) = w2[offs_c][:, :]  ;  dot(w2t, p) = (BLOCK_C, BLOCK_M)
    w2t = tl.load(w2_ptr + offs_c[:, None] * H + offs_h[None, :],
                  mask=mask_c[:, None], other=0.0)
    out = tl.dot(w2t, p)  # (BLOCK_C, BLOCK_M)

    b2 = tl.load(b2_ptr + offs_c)
    out += b2[:, None]
    tl.store(out_ptr + offs_m[:, None] * C + offs_c[None, :],
             tl.trans(out),
             mask=mask_m[:, None] & mask_c[None, :])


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
        I = self.input_size
        H = self.hidden_size
        C = self.num_classes

        w1 = self.fc1.weight.contiguous()
        b1 = self.fc1.bias.contiguous()
        w2 = self.fc2.weight.contiguous()
        b2 = self.fc2.bias.contiguous()
        x = x.contiguous()

        out = torch.empty((M, C), dtype=x.dtype, device=x.device)

        BM = 8
        BI = 64
        BC = 16
        grid = (triton.cdiv(M, BM), triton.cdiv(C, BC))
        _fused_kernel[grid](
            x, w1, b1, w2, b2, out, M, I, H, C,
            Hc=H, Cc=C,
            BLOCK_M=BM, BLOCK_I=BI, BLOCK_C=BC,
        )
        return out
