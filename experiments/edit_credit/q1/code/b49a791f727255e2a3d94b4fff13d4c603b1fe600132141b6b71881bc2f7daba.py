import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _conv_gemm_kernel(
    X, W, Z,
    N, IC, KH, KW, H, Wd, M,
    IC_KH_KW, H_Wd,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for k0 in range(0, IC_KH_KW, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        a = tl.load(X + offs_m[:, None] * IC_KH_KW + offs_k[None, :])
        b = tl.load(W + offs_k[:, None] * M + offs_n[None, :])
        acc += tl.dot(a, b)
        tl.debug_barrier()
    c = acc.to(Z.dtype.element_ty)
    tl.store(Z + offs_m[:, None] * M + offs_n[None, :], c)


@triton.jit
def _sigmoid_kernel(
    P,
    M, N, H, Wd,
    M_N: tl.constexpr, BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    pid_h = tl.program_id(0)
    pid_w = tl.program_id(1)
    row = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    col = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
    r0 = row * Wd + col
    base = tl.zeros((BLOCK_H, BLOCK_W), tl.int32)
    base += r0[None, :]
    for j in range(M_N):
        v = tl.load(P + j * (H * Wd) + base).to(tl.float32)
        s = tl.sigmoid(v)
        tl.store(P + j * (H * Wd) + base, s.to(P.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias_shape):
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.kernel_size = int(kernel_size)
        self.stride = int(stride)
        self.padding = int(padding)
        # conv exists ONLY so .weight/.bias RNG values are RNG-identical to reference init.
        # It is never used in forward (forward runs its own Triton GEMM-conv).
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size,
                              stride=stride, padding=padding)
        self.register_buffer("weight", self.conv.weight)
        self.register_buffer("bias", self.conv.bias)
        self.register_buffer("bias2", nn.Parameter(torch.randn(bias_shape)).detach())

    def forward(self, x):
        B, IC, H, Wd = x.shape
        KH = KW = self.kernel_size
        stride = self.stride
        pad = self.padding
        OC = self.out_channels
        H_out = (H + 2 * pad - KH) // stride + 1
        W_out = (Wd + 2 * pad - KW) // stride + 1

        X = x.contiguous()
        Xp = torch.zeros((B, IC, H + 2 * pad, Wd + 2 * pad), dtype=X.dtype, device=X.device)
        if pad > 0:
            Xp[:, :, pad:pad + H, pad:pad + Wd] = X
        A = Xp.reshape(B, IC * KH * KW, H_out * W_out)

        Bmat = self.weight.view(OC, IC, KH, KW).reshape(OC, IC * KH * KW)
        Z = torch.empty((B, H_out * W_out, OC), dtype=X.dtype, device=X.device)

        BM = 32
        BN = 16
        BK = 16
        grid = (triton.cdiv(H_out * W_out, BM), triton.cdiv(OC, BN))
        _conv_gemm_kernel[grid](X, Bmat, Z, B, IC, KH, KW, H_out, W_out, OC,
                                IC * KH * KW, H_out * W_out,
                                BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK)

        M_N = B * H_out * W_out
        P = Z.view(M_N, OC).t().contiguous()
        P = P.view(B, OC, H_out, W_out)
        P = P + self.bias2
        P = torch.sigmoid(P)
        P = torch.min(P, dim=1)[0]
        return P


def get_inputs():
    batch_size = 128
    in_channels = 3
    height, width = 32, 32
    return [torch.randn(batch_size, in_channels, height, width)]


def get_init_inputs():
    in_channels = 3
    out_channels = 16
    kernel_size = 3
    stride = 1
    padding = 1
    bias_shape = (out_channels, 1, 1)
    return [in_channels, out_channels, kernel_size, stride, padding, bias_shape]
