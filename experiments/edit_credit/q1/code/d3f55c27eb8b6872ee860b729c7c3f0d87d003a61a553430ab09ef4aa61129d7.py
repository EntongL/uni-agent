import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fc1_act_kernel(
    x_ptr, w1_ptr, b1_ptr, p_ptr,
    M, I, H,
    Hc: tl.constexpr,
    BM: tl.constexpr, BI: tl.constexpr, BH: tl.constexpr,
):
    # Each program computes a (BM, H) block of the post-activation probabilities.
    # The hidden dim is chunked into BH-wide register tiles so no operand is too wide.
    pid_m = tl.program_id(0)
    offs_m = pid_m * BM + tl.arange(0, BM)
    mask_m = offs_m < M

    p = tl.zeros((BM, Hc), dtype=tl.float32)
    for h0 in range(0, H, BH):
        offs_h = h0 + tl.arange(0, BH)
        # fc1 chunk: (BM, BH) = x @ w1^T + b1 ; relu
        acc = tl.zeros((BM, BH), dtype=tl.float32)
        for i0 in range(0, I, BI):
            offs_i = i0 + tl.arange(0, BI)
            mask_i = offs_i < I
            x = tl.load(x_ptr + offs_m[:, None] * I + offs_i[None, :],
                        mask=mask_m[:, None] & mask_i[None, :], other=0.0)
            # w1 (H, I): slice (BH, BI) then transpose to (BI, BH)
            w1t = tl.trans(tl.load(w1_ptr + offs_h[:, None] * I + offs_i[None, :],
                                   mask=mask_i[None, :], other=0.0))
            acc = tl.dot(x, w1t, acc)

        b1 = tl.load(b1_ptr + offs_h)
        h = tl.maximum(acc + b1[None, :], 0.0)  # relu

        # softmax over hidden (axis=1), then hardtanh
        hmax = tl.max(h, axis=1)
        e = tl.exp(h - hmax[:, None])
        denom = tl.sum(e, axis=1)
        pc = e / denom[:, None]
        pc = tl.minimum(pc, 1.0)

        p = tl.join(p, pc).reshape(BM, Hc)

    tl.store(p_ptr + offs_m[:, None] * Hc + tl.arange(0, Hc)[None, :], p,
             mask=mask_m[:, None])


@triton.jit
def _fc2_kernel(
    p_ptr, w2_ptr, b2_ptr, out_ptr,
    M, H, C,
    Hc: tl.constexpr, Cc: tl.constexpr,
    BM: tl.constexpr, BH: tl.constexpr,
):
    # GEMM tile: out (BM, Cc) = p @ w2^T + b2
    pid_m = tl.program_id(0)
    offs_m = pid_m * BM + tl.arange(0, BM)
    mask_m = offs_m < M
    offs_c = tl.arange(0, Cc)

    acc = tl.zeros((BM, Cc), dtype=tl.float32)
    for h0 in range(0, H, BH):
        offs_h = h0 + tl.arange(0, BH)
        mask_h = offs_h < H
        p = tl.load(p_ptr + offs_m[:, None] * Hc + offs_h[None, :],
                    mask=mask_m[:, None] & mask_h[None, :], other=0.0)
        # w2 (C, H): slice (Cc, BH) then transpose to (BH, Cc)
        w2t = tl.trans(tl.load(w2_ptr + offs_c[:, None] * Hc + offs_h[None, :],
                               mask=mask_h[None, :], other=0.0))
        acc = tl.dot(p, w2t, acc)

    b2 = tl.load(b2_ptr + offs_c)
    acc += b2[None, :]
    tl.store(out_ptr + offs_m[:, None] * Cc + offs_c[None, :], acc,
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

        p = torch.empty((M, H), dtype=x.dtype, device=x.device)
        out = torch.empty((M, C), dtype=x.dtype, device=x.device)

        # K1: fc1 + relu + softmax + hardtanh -> p  (BM=16, BI=64, BH=128)
        BM1, BI1, BH1 = 16, 64, 128
        _fc1_act_kernel[(triton.cdiv(M, BM1),)](
            x, w1, b1, p, M, I, H,
            Hc=H, BM=BM1, BI=BI1, BH=BH1,
        )

        # K2: fc2 -> out  (BM=16, BH=128)
        BM2, BH2 = 16, 128
        _fc2_kernel[(triton.cdiv(M, BM2),)](
            p, w2, b2, out, M, H, C,
            Hc=H, Cc=C, BM=BM2, BH=BH2,
        )

        return out
