import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hs_flat(X, Y, R, C, lam, R_PER, K_BLOCK: tl.constexpr):
    # Flat loop: one program owns R_PER rows, each row length C (a channel's time axis).
    # X fp32 [R, C] contig, Y fp16 [R, C] contig (quantization point, mirrors NPU native fp16).
    pid = tl.program_id(0)
    c = tl.arange(0, K_BLOCK)
    cm = c < C
    rbase = pid * R_PER
    for rr in tl.static_range(R_PER):
        r = rbase + rr
        x = tl.load(X + r * C + c, mask=cm, other=0.0)
        a = tl.abs(x)
        hs = tl.where(a > lam, x - tl.where(x >= 0, lam, -lam), 0.0)
        tl.store(Y + r * C + c, hs.to(Y.dtype.element_ty), mask=cm)


@triton.jit
def _pool_flat(HS, OUT, C, L, Lout, K, S, L_PER, K_BLOCK: tl.constexpr):
    # Flat loop: one program owns L_PER contiguous channels of ONE row (b,m).
    # HS fp16 [C, L] contig; OUT fp16 [C, Lout] contig.
    # PyTorch AvgPool1d: per-window fp32 sum / in-window count, cast to dtype.
    pid = tl.program_id(0)
    cb = pid * L_PER
    LBLK = L_PER * K_BLOCK
    kk = tl.arange(0, LBLK)
    j = cb + kk // K_BLOCK
    kcol = kk % K_BLOCK
    jw = j * S + kcol
    jmask = jw < L
    src = HS + j[:, None] * L + kcol[None, :]
    a = tl.load(src, mask=jmask, other=0.0).to(tl.float32)
    cnt = tl.sum(tl.where(jmask, 1.0, 0.0), 1)
    res = tl.sum(a, 1) / cnt
    res = res.to(OUT.dtype.element_ty)
    ob = OUT + j[:, None] * Lout + kcol[None, :]
    tl.store(ob, res, mask=(kcol[None, :] < Lout))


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
        lam = self.lambd
        K = self.kernel_size
        S = self.stride
        Lout = (L - K) // S + 1
        R = B * M
        K_BLOCK = triton.next_power_of_2(max(K, 1))

        # NPU native path is fp16 for Hardshrink + AvgPool1d: quantize hs to fp16,
        # fp32-accumulate the window, cast the mean to fp16. No-op if storage is fp16.
        qd = torch.float16

        xs = x.to(torch.float32)
        hs = torch.empty((R, L), device=dev, dtype=qd)
        R_PER = max(1, triton.cdiv(R, 4096))
        _hs_flat[(triton.cdiv(R, R_PER),)](xs, hs, R, L, lam, R_PER, K_BLOCK=K_BLOCK, num_warps=4)

        out = torch.empty((R, Lout), device=dev, dtype=qd)
        L_PER = max(1, triton.cdiv(M, 8192))
        _pool_flat[(triton.cdiv(M, L_PER),)](hs, out, M, L, Lout, K, S, L_PER, K_BLOCK=K_BLOCK, num_warps=4)

        if x.dtype == torch.float16:
            return out.view(B, M, Lout)
        return out.view(B, M, Lout).to(x.dtype)
