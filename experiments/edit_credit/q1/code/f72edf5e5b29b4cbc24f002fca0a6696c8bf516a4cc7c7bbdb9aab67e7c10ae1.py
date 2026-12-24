import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hs_kernel(X, Y, M, K, lambd, K_BLOCK: tl.constexpr):
    # X: fp32 [B, M, K] contiguous. Y: storage-dtype [B, M, K].
    # Per channel m: hs = where(|x|>lam, x - sign(x)*lam, 0), then cast to storage dtype.
    # Row m is handled by program (pid_b, pid_m).
    pid_b = tl.program_id(0)
    pid_m = tl.program_id(1)
    col = tl.arange(0, K_BLOCK)
    mask = col < K
    xb = X + (pid_b * M + pid_m) * K + col
    x = tl.load(xb, mask=mask, other=0.0)  # fp32
    a = tl.abs(x)
    hs = tl.where(a > lambd, x - tl.where(x >= 0, lambd, -lambd), 0.0)
    yv = hs.to(Y.dtype.element_ty)
    yb = Y + (pid_b * M + pid_m) * K + col
    tl.store(yb, yv, mask=mask)


@triton.jit
def _pool_kernel(Y, OUT, M, L, Lout, K, stride,
                 BLOCK_M: tl.constexpr, K_BLOCK: tl.constexpr):
    # Y: storage-dtype [B, M, L] contiguous. OUT: storage-dtype [B, M, Lout].
    # PyTorch AvgPool1d: per window sum in fp32 then divide by in-window count, cast to dtype.
    pid_b = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_n = tl.program_id(2)
    kcol = tl.arange(0, K_BLOCK)
    j = pid_n * stride + kcol
    jmask = j < L
    base = (pid_b * M + pid_m) * L
    src = Y + base + j
    val = tl.load(src, mask=jmask, other=0.0).to(tl.float32)
    acc = tl.sum(val)
    cnt = tl.sum(tl.where(jmask, 1.0, 0.0))
    res = (acc / cnt).to(OUT.dtype.element_ty)
    outb = OUT + (pid_b * M + pid_m) * Lout + pid_n
    tl.store(outb, res)


def _cdiv(a, b):
    return (a + b - 1) // b


class ModelNew(nn.Module):
    def __init__(self, hardshrink_lambda, kernel_size, stride):
        super().__init__()
        self.lambd = float(hardshrink_lambda)
        self.kernel_size = int(kernel_size)
        self.stride = int(stride)

    def forward(self, x):
        x = x.contiguous()
        B, M, L = x.shape
        dev = x.device
        dtype = x.dtype
        lam = self.lambd
        K = self.kernel_size
        S = self.stride
        Lout = (L - K) // S + 1

        K_BLOCK = triton.next_power_of_2(max(K, 1))
        M_BLOCK = triton.next_power_of_2(max(M, 1))
        KBL = triton.next_power_of_2(max(K, 1))

        if x.is_floating_point():
            xs = x.to(torch.float32)
            hs = torch.empty((B, M, L), device=dev, dtype=dtype)
            _hs_kernel[(B, M)](xs, hs, M, L, lam, K_BLOCK=K_BLOCK, num_warps=4)
            out = torch.empty((B, M, Lout), device=dev, dtype=dtype)
            _pool_kernel[(B, M, Lout)](hs, out, M, L, Lout, K, S,
                                       BLOCK_M=M_BLOCK, K_BLOCK=KBL, num_warps=4)
            return out

        # Non-floating dtype fallback: run pure fp32 pipeline (mirrors PyTorch fp32-accumulation).
        xs = x.to(torch.float32)
        hs = torch.empty((B, M, L), device=dev, dtype=dtype)
        _hs_kernel[(B, M)](xs, hs, M, L, lam, K_BLOCK=K_BLOCK, num_warps=4)
        out = torch.empty((B, M, Lout), device=dev, dtype=dtype)
        _pool_kernel[(B, M, Lout)](hs, out, M, L, Lout, K, S,
                                   BLOCK_M=M_BLOCK, K_BLOCK=KBL, num_warps=4)
        return out
