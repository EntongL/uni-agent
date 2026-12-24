import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv_transpose_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    C, H, W, CO, KS, S, P, OP,
    HO, WO,
    BLOCK_M: tl.constexpr,
):
    pid = tl.program_id(0)
    pid_n = pid // (CO // BLOCK_M)
    pid_co = (pid % (CO // BLOCK_M)) * BLOCK_M

    w_out = pid_n % WO
    h_out = pid_n // WO

    m_off = tl.arange(0, BLOCK_M)
    m_mask = m_off < (CO - pid_co)

    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for kh in tl.range(0, KS):
        for kw in tl.range(0, KS):
            h_in = (h_out - kh + P) // S
            w_in = (w_out - kw + P) // S
            ok = (h_in >= 0) & (h_in < H) & (w_in >= 0) & (w_in < W)
            if ok:
                for c_in in tl.range(0, C):
                    xv = tl.load(x_ptr + ((pid_n * C + c_in) * H + w_in).to(tl.int64) * H + h_in)
                    wv = tl.load(w_ptr + (pid_co + m_off) * C * KS * KS + c_in * KS * KS + kh * KS + kw, mask=m_mask, other=0.0)
                    acc += xv * wv

    acc += tl.load(b_ptr + pid_co + m_off, mask=m_mask, other=0.0)
    tl.store(out_ptr + (pid_n * CO + pid_co + m_off).to(tl.int64), acc.to(out_ptr.dtype.element_ty), mask=m_mask)


@triton.jit
def _conv2d_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    C_in, C_out, KS,
    BLOCK_C: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    pid_n = pid // (C_out // BLOCK_C)
    pid_co = (pid % (C_out // BLOCK_C)) * BLOCK_C

    c_off = tl.arange(0, BLOCK_C)
    k_off = tl.arange(0, BLOCK_K)
    co_mask = c_off < (C_out - pid_co)
    k_mask = k_off < C_in
    wm_mask = k_mask[:, None] & co_mask[None, :]
    k2d = k_off[:, None]
    c2d = c_off[None, :]

    for h_out in tl.range(0, 32):
        for w_out in tl.range(0, 32):
            base_out = (pid_n * C_out + pid_co).to(tl.int64) * 1024 + h_out * 32 + w_out
            acc = tl.zeros((BLOCK_C, BLOCK_K), dtype=tl.float32)
            for kh in tl.range(0, KS):
                for kw in tl.range(0, KS):
                    cin = h_out + kh - 1
                    cwn = w_out + kw - 1
                    ok = (cin >= 0) & (cin < 32) & (cwn >= 0) & (cwn < 32)
                    if ok:
                        xv = tl.load(x_ptr + (pid_n * C_in + k_off).to(tl.int64) * 1024 + cin * 32 + cwn, mask=k_mask, other=0.0)
                        wv = tl.load(w_ptr + (k2d + pid_co + c2d).to(tl.int64) * KS * KS + kh * KS + kw, mask=wm_mask, other=0.0)
                        acc += xv[:, None] * wv

            bv = tl.load(b_ptr + pid_co + c_off, mask=co_mask, other=0.0)
            acc += bv[None, :]
            tl.store(out_ptr + base_out + c2d * 1024 + k2d, acc.to(out_ptr.dtype.element_ty), mask=co_mask[:, None] & k_mask[None, :])


@triton.jit
def _relu_kernel(
    x_ptr,
    n_elem,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elem
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.maximum(x, 0.0)
    tl.store(x_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, module_dict):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding
        )
        self.module_dict = nn.ModuleDict(module_dict)

    def forward(self, x):
        ct = self.conv_transpose
        C_in = ct.in_channels
        CO = ct.out_channels
        KS = ct.kernel_size[0]
        S = ct.stride[0]
        P = ct.padding[0]
        OP = ct.output_padding[0]
        wT = ct.weight.data
        bT = ct.bias.data

        N, C, H, W = x.shape
        H_out = (H - 1) * S - 2 * P + KS + OP
        W_out = (W - 1) * S - 2 * P + KS + OP
        out1 = torch.empty((N, CO, H_out, W_out), dtype=x.dtype, device=x.device)

        x4 = x.contiguous()
        grid1 = (N * H_out * W_out,)
        _conv_transpose_kernel[grid1](
            x4, wT, bT, out1, C, H, W, CO, KS, S, P, OP, H_out, W_out, BLOCK_M=16,
        )

        conv1 = self.module_dict["conv1"]
        C1_in = conv1.in_channels
        C1_out = conv1.out_channels
        KS1 = conv1.kernel_size[0]
        w1 = conv1.weight.data
        b1 = conv1.bias.data

        N2, C2, H2, W2 = out1.shape
        out2 = torch.empty((N2, C1_out, H2, W2), dtype=out1.dtype, device=out1.device)
        grid2 = (N2 * C1_out,)
        _conv2d_kernel[grid2](out1, w1, b1, out2, C2, C1_out, KS1, BLOCK_C=16, BLOCK_K=16)

        n_elem = out2.numel()
        grid_r = (triton.cdiv(n_elem, 1024),)
        _relu_kernel[grid_r](out2, n_elem, BLOCK=1024)

        conv2 = self.module_dict["conv2"]
        C3_in = conv2.in_channels
        C3_out = conv2.out_channels
        KS3 = conv2.kernel_size[0]
        w3 = conv2.weight.data
        b3 = conv2.bias.data

        N4, C4, H4, W4 = out2.shape
        out4 = torch.empty((N4, C3_out, H4, W4), dtype=out2.dtype, device=out2.device)
        grid4 = (N4 * C3_out,)
        _conv2d_kernel[grid4](out2, w3, b3, out4, C4, C3_out, KS3, BLOCK_C=16, BLOCK_K=16)

        return out4
