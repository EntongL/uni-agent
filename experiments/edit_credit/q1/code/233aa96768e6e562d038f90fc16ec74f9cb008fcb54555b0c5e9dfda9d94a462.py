import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_fc1_act_fc2_kernel(
    x_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, out_ptr,
    M, I, H, C,
    Hc: tl.constexpr, Cc: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_I: tl.constexpr, BLOCK_H: tl.constexpr,
):
    pid_m = tl.program_id(0)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < M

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

    # ---- softmax over the hidden dim (axis=1) ----
    hmax = tl.max(h, axis=1)
    e = tl.exp(h - hmax[:, None])
    denom = tl.sum(e, axis=1)
    p = e / denom[:, None]
    p = tl.minimum(p, 1.0)  # hardtanh (softmax already in [0,1])

    # ---- fc2: out (BLOCK_M, Cc) = p @ w2^T + b2 ----
    out = tl.zeros((BLOCK_M, Cc), dtype=tl.float32)
    for h0 in range(0, H, BLOCK_H):
        offs_hc = h0 + tl.arange(0, BLOCK_H)
        p_t = tl.trans(p)
        w2t = tl.load(w2_ptr + tl.arange(0, Cc)[:, None] * H + offs_hc[None, :],
                      mask=(offs_hc < H)[None, :], other=0.0)
        out = tl.dot(p_t, w2t, out)

    offs_c = tl.arange(0, Cc)
    b2 = tl.load(b2_ptr + offs_c)
    out += b2[None, :]
    tl.store(out_ptr + offs_m[:, None] * C + offs_c[None, :], out,
             mask=mask_m[:, None])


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
        BH = 64
        grid = (triton.cdiv(M, BM),)
        _fused_fc1_act_fc2_kernel[grid](
            x, w1, b1, w2, b2, out, M, I, H, C,
            Hc=H, Cc=C,
            BLOCK_M=BM, BLOCK_I=BI, BLOCK_H=BH,
        )
        return out
