import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _conv1d_ge_fp64_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    B, C_in, C_out, L, L_out,
    K: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    # conv1d(padding=0) then ge(0) -> bool. Grid=(C_out*cdiv(L_out,BLOCK_T), cdiv(B,BLOCK_B)).
    # out[b,oc,t] = (bias[oc] + sum_ic sum_k x[b,ic,t+k]*w[oc,ic,k]) >= 0
    # FP64 accumulation: fp32 products exact in fp64; partial sums exact; final single
    # RNE to fp32 -> bit-identical sign to the reference conv1d (deterministic clean path).
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)
    num_tiles = tl.cdiv(L_out, BLOCK_T)
    pid_oc = pid0 // num_tiles
    pid_t = pid0 % num_tiles
    t_start = pid_t * BLOCK_T
    t_offsets = t_start + tl.arange(0, BLOCK_T)
    t_mask = t_offsets < L_out
    b_start = pid1 * BLOCK_B
    for bi in tl.static_range(BLOCK_B):
        b_idx = b_start + bi
        base_x = b_idx * (C_in * L) + (t_start + t_offsets)
        acc = tl.zeros((BLOCK_T,), dtype=tl.float64)
        for ic in range(C_in):
            base_ic = base_x + ic * L
            wbase = pid_oc * (C_in * K) + ic * K
            for k in tl.static_range(K):
                xv = tl.load(x_ptr + (base_ic + k), mask=t_mask, other=0.0).to(tl.float64)
                wv = tl.load(w_ptr + (wbase + k)).to(tl.float64)
                acc = tl.math.fma(xv, wv, acc)
        bv = tl.load(b_ptr + pid_oc).to(tl.float64)
        s64 = acc + bv
        s32 = s64.to(tl.float32)
        ge_val = (s32 >= 0.0).to(tl.int8)
        out_off = b_idx * (C_out * L_out) + pid_oc * L_out + t_offsets
        tl.store(out_ptr + out_off, ge_val, mask=t_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.bias_shape = bias_shape
        self.conv1d_weights = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size))
        self.conv1d_bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        B, C_in, L = x.shape
        C_out = self.out_channels
        K = self.kernel_size
        L_out = L - K + 1
        out = torch.empty((B, C_out, L_out), device=x.device, dtype=torch.bool)
        BLOCK_T = 64
        BLOCK_B = 8
        num_tiles = triton.cdiv(L_out, BLOCK_T)
        grid0 = C_out * num_tiles
        grid1 = triton.cdiv(B, BLOCK_B)
        _conv1d_ge_fp64_kernel[(grid0, grid1)](
            x, self.conv1d_weights, self.conv1d_bias, out,
            B, C_in, C_out, L, L_out,
            K=K, BLOCK_T=BLOCK_T, BLOCK_B=BLOCK_B,
        )
        return out
