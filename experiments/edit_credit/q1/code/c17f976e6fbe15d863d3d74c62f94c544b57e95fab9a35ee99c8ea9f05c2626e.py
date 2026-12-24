import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# --------------------------- Triton kernels ---------------------------

@triton.jit
def _relu_kernel(Xp, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(Xp + offs, mask=mask)
    tl.store(Xp + offs, tl.maximum(x, 0.0), mask=mask)


@triton.jit
def _im2col_gemm(Ap, Bp, Cp,
                 M, N, K,
                 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # C[M,N] = A[M,K] @ B[K,N]   (both row-major)
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    A_ptr = Ap + rm[:, None] * K + rk[None, :]
    B_ptr = Bp + rk[:, None] * N + rn[None, :]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        a = tl.load(A_ptr)
        b = tl.load(B_ptr)
        acc += tl.dot(a, b)
        A_ptr += BK
        B_ptr += BK
    c_ptr = Cp + rm[:, None] * N + rn[None, :]
    tl.store(c_ptr, acc.to(Cp.dtype.element_ty))


# --------------------------- GEMM wrapper ---------------------------

def _gemm(A, B, C, M, N, K):
    """C[M,N] = A[M,K] @ B[K,N], all row-major contiguous."""
    if M == 0 or N == 0 or K == 0:
        return
    BM = 32 if M <= 64 else 64
    BN = 32 if N <= 64 else 64
    BK = 32 if K <= 64 else 64
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    _im2col_gemm[grid](A, B, C, M, N, K, BM, BN, BK)


# --------------------------- Model ---------------------------

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, module_dict):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding
        )
        self.module_dict = nn.ModuleDict(module_dict)

    def forward(self, x):
        # Stage 0: ConvTranspose2d
        x = F.conv_transpose2d(x, self.conv_transpose.weight, self.conv_transpose.bias,
                               stride=self.conv_transpose.stride,
                               padding=self.conv_transpose.padding,
                               output_padding=self.conv_transpose.output_padding,
                               groups=self.conv_transpose.groups,
                               dilation=self.conv_transpose.dilation)

        # Stage 1: conv1 (Conv2d)
        c1 = self.module_dict["conv1"]
        N, C, H, W = x.shape
        K, P = c1.kernel_size[0], c1.padding[0]
        OC = c1.out_channels
        KH = K * K
        Mp = F.unfold(x, (K, K), padding=P)            # [N, C*K*K, H*W]
        Mp = Mp.reshape(N, C * KH, H * W)
        W1 = c1.weight.reshape(OC, C * KH)             # [OC, C*K*K]
        C1 = torch.empty(N, OC, H * W, device=x.device, dtype=x.dtype)
        _gemm(Mp, W1, C1, N, OC, C * KH)
        if c1.bias is not None:
            C1 += c1.bias.reshape(1, OC, 1)
        x = C1.view(N, OC, H, W)

        # Stage 2: ReLU (in-place elementwise Triton kernel)
        numel = x.numel()
        BLOCK = 1024
        _relu_kernel[(triton.cdiv(numel, BLOCK),)](x, numel, BLOCK=BLOCK)

        # Stage 3: conv2 (Conv2d)
        c2 = self.module_dict["conv2"]
        N2, C2, H2, W2 = x.shape
        K2, P2 = c2.kernel_size[0], c2.padding[0]
        OC2 = c2.out_channels
        KH2 = K2 * K2
        Mp2 = F.unfold(x, (K2, K2), padding=P2)        # [N, C2*K*K, H*W]
        Mp2 = Mp2.reshape(N2, C2 * KH2, H2 * W2)
        W2 = c2.weight.reshape(OC2, C2 * KH2)
        C2t = torch.empty(N2, OC2, H2 * W2, device=x.device, dtype=x.dtype)
        _gemm(Mp2, W2, C2t, N2, OC2, C2 * KH2)
        if c2.bias is not None:
            C2t += c2.bias.reshape(1, OC2, 1)
        x = C2t.view(N2, OC2, H2, W2)

        return x
