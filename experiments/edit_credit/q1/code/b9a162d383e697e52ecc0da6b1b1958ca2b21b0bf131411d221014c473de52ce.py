import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference operator (softmax -> multinomial -> matmul) ported to Triton.
# forward(input_tensor) computes, in order:
#   probabilities = softmax(self.weight, dim=1)      # row-softmax of the weight
#   samples       = multinomial(probabilities, num_samples, replacement=True)
#   result        = mm(input_tensor, self.weight.t())
# and returns result (M x OF).
#
# The row-softmax and the matmul run as Triton kernels; multinomial (no closed
# form) runs via torch.multinomial on the softmax probabilities.
#
# Precision: torch.mm runs fp32 here (x and W are fp32), so the GEMM keeps both
# operands fp32 (exact per-term product; only the reduction order differs from
# torch.mm by a few fp32 ulps).  Casting the operands to fp16 before tl.dot would
# round each weight to fp16 (relative error ~2^-12) and fail the ~1.5e-5
# tolerance on small-magnitude positions.


# Row-wise softmax over dim=1 of W (OF x F), one program per row, fp32.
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


# GEMM: result = x @ W^T, result[b, of] = sum_f x[b, f] * W[of, f].
# result is (M, OF).  One program owns one (BM x BOF) output tile and loops the
# K=F reduction in BF chunks.  fp32 operands, fp32 tl.dot accumulation.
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
        BM = 32
        BOF = 32
        BF = 64
        w = self.weight  # reused across the reference steps

        # step 1: probabilities = softmax(W, dim=1)  (Triton, fp32)
        probabilities = torch.empty((OF, F), device=dev, dtype=torch.float32)
        _row_softmax_kernel[(OF,)](w, probabilities, F, NCOLS=F2)

        # step 2: samples = multinomial(probabilities, num_samples, replacement=True)
        samples = torch.multinomial(probabilities, self.num_samples, replacement=True)

        # step 3: result = mm(x, W^T)  (Triton fp32 GEMM)
        result = torch.empty((M, OF), device=dev, dtype=torch.float32)
        grid = (triton.cdiv(M, BM), triton.cdiv(OF, BOF))
        _weighted_mm_kernel[grid](x, w, result, M, F, OF,
                                  BM=BM, BF=BF, BOF=BOF)
        return result
