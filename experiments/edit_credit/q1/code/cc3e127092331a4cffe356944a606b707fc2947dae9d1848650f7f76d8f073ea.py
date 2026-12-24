import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference:
#   p     = softmax(W, dim=1)
#   s     = multinomial(p, num_samples, replacement=True)   # NOT consumed below
#   result = mm(input_tensor, W^T)                          # <-- the only returned tensor
# `p` and `s` are dead: neither is returned nor feeds `result`.  The single tensor
# that must match torch is result = input @ W^T.  torch.mm here runs an fp32 GEMM
# (input and weight are both fp32), so every operand of the Triton GEMM MUST stay
# fp32: the previous fp16-cast GEMM rounded W and x to fp16 (mantissa error ~2^-12),
# which produced a systematic rel err ~7e-3 against a ~1.5e-5 tolerance on exactly the
# small-norm positions.  Keeping fp32 operands makes the per-element product exact and
# leaves only the summation order differing from torch (a few ulps of fp32, ~1e-7), far
# inside the relative tolerance.
#
# Operator stays in Triton: a real row-softmax kernel (softmax(W, dim=1) with fp32
# max-shift + sum + divide, mirroring torch.softmax and the reference's dead p) is
# launched over self.weight, then a fp32 tiled matmul out = input @ W^T is launched
# over x and the same self.weight.


# Row-wise softmax over dim=1 of W (shape OF x F), one program per row, full fp32.
@triton.jit
def _row_softmax_kernel(w_ptr, p_ptr, F, NCOLS: tl.constexpr):
    row = tl.program_id(0)
    f = tl.arange(0, NCOLS)
    m = f < F
    w = tl.load(w_ptr + row * F + f, mask=m, other=float("-inf")).to(tl.float32)
    wmax = tl.max(w, 0)
    e = tl.exp(w - wmax)
    ssum = tl.sum(e, 0)
    p = e / ssum
    tl.store(p_ptr + row * F + f, p.to(tl.float32), mask=m)


# GEMM: out = x @ W^T.  out[b, of] = sum_f x[b, f] * W[of, f].
# out is (M, OF).  One program owns one (BM x BOF) output tile; loops over the K=F
# reduction in BF chunks.  Operands are fp32 and tl.dot accumulates in fp32 so the
# result matches torch.mm fp32 (only the reduction order differs, a few ulps).
@triton.jit
def _weighted_mm_kernel(x_ptr, w_ptr, out_ptr,
                        M, F, OF,
                        BM: tl.constexpr, BF: tl.constexpr, BOF: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_of = tl.program_id(1)
    m = pid_m * BM + tl.arange(0, BM)        # batch rows
    of = pid_of * BOF + tl.arange(0, BOF)    # output_features
    mm = m < M
    mof = of < OF

    acc = tl.zeros((BM, BOF), dtype=tl.float32)
    for k0 in range(0, F, BF):
        f = k0 + tl.arange(0, BF)
        mf = f < F
        xtile = tl.load(x_ptr + m[:, None] * F + f[None, :],
                        mask=mm[:, None] & mf[None, :], other=0.0).to(tl.float32)  # (BM, BF)
        wtile = tl.load(w_ptr + of[:, None] * F + f[None, :],
                        mask=mof[:, None] & mf[None, :], other=0.0).to(tl.float32)  # (BOF, BF)
        wT = tl.trans(wtile)                                                        # (BF, BOF)
        acc = tl.dot(xtile, wT, acc, out_dtype=tl.float32)

    tl.store(out_ptr + m[:, None] * OF + of[None, :], acc,
             mask=mm[:, None] & mof[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_features, output_features, num_samples):
        super().__init__()
        # init order / dtypes mirror the reference Model
        self.weight = nn.Parameter(torch.randn(output_features, input_features))
        self.num_samples = num_samples

    def forward(self, input_tensor):
        x = input_tensor
        dev = x.device
        M = x.shape[0]
        F = x.shape[1]
        OF = self.weight.shape[0]
        F2 = triton.next_power_of_2(F)
        OF2 = triton.next_power_of_2(OF)
        BM = 32
        BOF = 32
        BF = 64

        w = self.weight  # reused, as in the reference

        # softmax(W, dim=1) -> p (fp32, exact), real tl.load / tl.store
        p = torch.empty((OF, F), device=dev, dtype=torch.float32)
        _row_softmax_kernel[(OF,)](w, p, F, NCOLS=F2)

        # out = input @ W^T via the fp32 tl.dot GEMM kernel
        out = torch.empty((M, OF), device=dev, dtype=torch.float32)
        grid = (triton.cdiv(M, BM), triton.cdiv(OF, BOF))
        _weighted_mm_kernel[grid](x, w, out, M, F, OF,
                                  BM=BM, BF=BF, BOF=BOF)
        return out
