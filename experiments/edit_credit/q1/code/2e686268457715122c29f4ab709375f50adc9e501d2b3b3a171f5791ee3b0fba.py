import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_relu_softmax_hardtanh_kernel(
    x_ptr, w1_ptr, b1_ptr,
    h_ptr,
    M, H,
    BLOCK_M: tl.constexpr, BLOCK_H: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    mask_m = offs_m < M
    mask_h = offs_h < H

    # x : (M, H), relu -> h
    x = tl.load(x_ptr + offs_m[:, None] * H + offs_h[None, :],
                mask=mask_m[:, None] & mask_h[None, :], other=0.0)
    w1 = tl.load(w1_ptr + offs_h[:, None] * H + offs_h[None, :])
    b1 = tl.load(b1_ptr + offs_h)

    acc = tl.dot(x, tl.trans(w1)) + b1[None, :]
    h = tl.maximum(acc, 0.0)

    # softmax over h (within this program's rows, H cols)
    hmax = tl.max(h, axis=1)
    e = tl.exp(h - hmax[:, None])
    denom = tl.sum(e, axis=1)
    p = e / denom[:, None]
    # hardtanh: clamp to [-1, 1]; softmax in [0,1] so only upper clamp matters
    p = tl.minimum(p, 1.0)

    tl.store(h_ptr + offs_m[:, None] * H + offs_h[None, :], p,
             mask=mask_m[:, None] & mask_h[None, :])


@triton.jit
def _linear_kernel(
    p_ptr, w2_ptr, b2_ptr, out_ptr,
    M, H, C,
    BLOCK_M: tl.constexpr, BLOCK_H: tl.constexpr, BLOCK_C: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_c = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    offs_h = tl.arange(0, BLOCK_H)
    mask_m = offs_m < M
    mask_c = offs_c < C

    acc = tl.zeros((BLOCK_M, BLOCK_C), dtype=tl.float32)
    for h0 in range(0, H, BLOCK_H):
        offs_hc = h0 + offs_h
        mask_h = offs_hc < H
        p = tl.load(p_ptr + offs_m[:, None] * H + offs_hc[None, :],
                    mask=mask_m[:, None] & mask_h[None, :], other=0.0)
        w = tl.load(w2_ptr + offs_c[:, None] * H + offs_hc[None, :],
                    mask=mask_c[:, None] & mask_h[None, :], other=0.0)
        acc = tl.dot(p, tl.trans(w), acc)

    b2 = tl.load(b2_ptr + offs_c)
    acc = acc + b2[None, :]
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
        H = self.hidden_size
        C = self.num_classes

        w1 = self.fc1.weight  # (H, input_size)
        b1 = self.fc1.bias    # (H,)
        w2 = self.fc2.weight  # (C, H)
        b2 = self.fc2.bias    # (C,)

        x = x.contiguous()
        h = torch.empty((M, H), dtype=x.dtype, device=x.device)

        BM = 16
        BH = max(16, triton.next_power_of_2(H))
        grid1 = (triton.cdiv(M, BM), triton.cdiv(H, BH))
        _linear_relu_softmax_hardtanh_kernel[grid1](
            x, w1, b1, h, M, H, BLOCK_M=BM, BLOCK_H=BH,
        )

        out = torch.empty((M, C), dtype=x.dtype, device=x.device)
        BC = max(16, triton.next_power_of_2(C))
        grid2 = (triton.cdiv(M, BM), triton.cdiv(C, BC))
        _linear_kernel[grid2](
            h, w2, b2, out, M, H, C,
            BLOCK_M=BM, BLOCK_H=BH, BLOCK_C=BC,
        )
        return out
