import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fc1_relu_softmax_hardtanh_kernel(
    x_ptr, w1_ptr, b1_ptr, h_ptr,
    M, I, H,
    BLOCK_M: tl.constexpr, BLOCK_H: tl.constexpr, BLOCK_I: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    mask_m = offs_m < M
    mask_h = offs_h < H

    acc = tl.zeros((BLOCK_M, BLOCK_H), dtype=tl.float32)
    for i0 in range(0, I, BLOCK_I):
        offs_i = i0 + tl.arange(0, BLOCK_I)
        mask_i = offs_i < I
        x = tl.load(x_ptr + offs_m[:, None] * I + offs_i[None, :],
                    mask=mask_m[:, None] & mask_i[None, :], other=0.0)
        w = tl.load(w1_ptr + offs_h[:, None] * I + offs_i[None, :],
                    mask=mask_h[:, None] & mask_i[None, :], other=0.0)
        acc += tl.sum(x[:, :, None] * w[None, :, :], axis=1)

    b1 = tl.load(b1_ptr + offs_h)
    acc += b1[None, :]
    h = tl.maximum(acc, 0.0)

    hmax = tl.max(h, axis=1)
    e = tl.exp(h - hmax[:, None])
    denom = tl.sum(e, axis=1)
    p = e / denom[:, None]
    p = tl.minimum(p, 1.0)

    tl.store(h_ptr + offs_m[:, None] * H + offs_h[None, :], p,
             mask=mask_m[:, None] & mask_h[None, :])


@triton.jit
def _fc2_kernel(
    h_ptr, w2_ptr, b2_ptr, out_ptr,
    M, H, C,
    BLOCK_M: tl.constexpr, BLOCK_C: tl.constexpr, BLOCK_H: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_c = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    mask_m = offs_m < M
    mask_c = offs_c < C

    acc = tl.zeros((BLOCK_M, BLOCK_C), dtype=tl.float32)
    for h0 in range(0, H, BLOCK_H):
        offs_h = h0 + tl.arange(0, BLOCK_H)
        mask_h = offs_h < H
        p = tl.load(h_ptr + offs_m[:, None] * H + offs_h[None, :],
                    mask=mask_m[:, None] & mask_h[None, :], other=0.0)
        w = tl.load(w2_ptr + offs_c[:, None] * H + offs_h[None, :],
                    mask=mask_c[:, None] & mask_h[None, :], other=0.0)
        acc += tl.sum(p[:, :, None] * w[None, :, :], axis=1)

    b2 = tl.load(b2_ptr + offs_c)
    acc += b2[None, :]
    tl.store(out_ptr + offs_m[:, None] * C + offs_c[None, :], acc,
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

        h = torch.empty((M, H), dtype=x.dtype, device=x.device)
        BM = 16
        BH = 128
        BI = 128
        grid1 = (triton.cdiv(M, BM), triton.cdiv(H, BH))
        _fc1_relu_softmax_hardtanh_kernel[grid1](
            x, w1, b1, h, M, I, H,
            BLOCK_M=BM, BLOCK_H=BH, BLOCK_I=BI,
        )

        out = torch.empty((M, C), dtype=x.dtype, device=x.device)
        BC = 16
        grid2 = (triton.cdiv(M, BM), triton.cdiv(C, BC))
        _fc2_kernel[grid2](
            h, w2, b2, out, M, H, C,
            BLOCK_M=BM, BLOCK_C=BC, BLOCK_H=128,
        )
        return out
