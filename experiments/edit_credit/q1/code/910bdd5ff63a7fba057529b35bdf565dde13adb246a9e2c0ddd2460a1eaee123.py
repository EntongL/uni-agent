import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fc1_relu_kernel(
    x_ptr, w1_ptr, b1_ptr, h_ptr,
    M, I, H,
    Hc: tl.constexpr,
    BM: tl.constexpr, BI: tl.constexpr, BH: tl.constexpr,
):
    # fc1 + relu, chunked over the hidden dim so no register tile is too wide.
    # h (BM, Hc) = relu(x @ w1^T + b1)
    pid_m = tl.program_id(0)
    offs_m = pid_m * BM + tl.arange(0, BM)
    mask_m = offs_m < M

    for h0 in range(0, H, BH):
        offs_h = h0 + tl.arange(0, BH)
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
        tl.store(h_ptr + offs_m[:, None] * Hc + offs_h[None, :], h,
                 mask=mask_m[:, None])


@triton.jit
def _softmax_hardtanh_kernel(
    h_ptr, p_ptr,
    M, H,
    Hc: tl.constexpr,
    BM: tl.constexpr, BH: tl.constexpr,
):
    # Full-row softmax (normalise over all H columns) + hardtanh, per row.
    pid_m = tl.program_id(0)
    offs_m = pid_m * BM + tl.arange(0, BM)
    mask_m = offs_m < M

    hmax = tl.full((BM,), float("-inf"), dtype=tl.float32)
    for h0 in range(0, H, BH):
        offs_h = h0 + tl.arange(0, BH)
        hc = tl.load(h_ptr + offs_m[:, None] * Hc + offs_h[None, :],
                     mask=mask_m[:, None], other=float("-inf"))
        hmax = tl.maximum(hmax, tl.max(hc, axis=1))

    denom = tl.zeros((BM,), dtype=tl.float32)
    for h0 in range(0, H, BH):
        offs_h = h0 + tl.arange(0, BH)
        hc = tl.load(h_ptr + offs_m[:, None] * Hc + offs_h[None, :],
                     mask=mask_m[:, None], other=0.0)
        e = tl.exp(hc - hmax[:, None])
        denom += tl.sum(e, axis=1)

    for h0 in range(0, H, BH):
        offs_h = h0 + tl.arange(0, BH)
        hc = tl.load(h_ptr + offs_m[:, None] * Hc + offs_h[None, :],
                     mask=mask_m[:, None], other=0.0)
        e = tl.exp(hc - hmax[:, None])
        pc = e / denom[:, None]
        pc = tl.minimum(pc, 1.0)  # hardtanh
        tl.store(p_ptr + offs_m[:, None] * Hc + offs_h[None, :], pc,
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

        h = torch.empty((M, H), dtype=x.dtype, device=x.device)
        p = torch.empty((M, H), dtype=x.dtype, device=x.device)
        out = torch.empty((M, C), dtype=x.dtype, device=x.device)

        BM, BI, BH = 16, 64, 128
        grid_m = triton.cdiv(M, BM)

        # K1: fc1 + relu -> h
        _fc1_relu_kernel[(grid_m,)](
            x, w1, b1, h, M, I, H,
            Hc=H, BM=BM, BI=BI, BH=BH,
        )
        # K2: full-row softmax + hardtanh -> p
        _softmax_hardtanh_kernel[(grid_m,)](
            h, p, M, H,
            Hc=H, BM=BM, BH=BH,
        )
        # K3: fc2 -> out
        _fc2_kernel[(grid_m,)](
            p, w2, b2, out, M, H, C,
            Hc=H, Cc=C, BM=BM, BH=BH,
        )

        return out
