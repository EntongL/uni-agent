import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_linear_softplus(
    lin_ptr, out_ptr,
    M, N,
    stride_lm, stride_ln,
    stride_om, stride_on,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # Reference chain (fp32):
    #   raw = x @ W^T + b                       (Linear)
    #   lin = maximum(raw, 0)                   (maximum with zeros_like)
    #   out = softplus(lin, beta=1, threshold=20)
    # The host already produced lin = maximum(raw, 0) so here every input is
    # >= 0.  For x >= 0, softplus(x) = log1p(exp(x)) = max(x,0) + log1p(exp(-|x|))
    #   = x + log(1 + exp(-x)).
    # We compute it in fp32 without any exp-overflow path:
    #   e = exp(-|x|) in (0,1];  log1p(e) = log(1+e)  [1+e in (1,2], log exact]
    #   out = max(x,0) + log(1+e)
    # which equals log1p(exp(x)) for all x>=0 (no catastrophic cancellation).
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)

    x = tl.load(lin_ptr + offs_m[:, None] * stride_lm + offs_n[None, :] * stride_ln,
                mask=mask, other=0.0).to(tl.float32)

    ax = tl.abs(x)
    e = tl.exp(-ax)              # in (0, 1]
    lp = tl.log(1.0 + e)         # log1p(exp(-|x|)), stable, finite
    out = tl.maximum(x, 0.0) + lp

    tl.store(out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
             out.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.linear1 = nn.Linear(in_features, 512)

    def forward(self, x):
        # linear + the redundant ReLU (zero cost: only raw<0 elements change,
        # and for raw>=0 the fused kernel is bit-exact on raw).  The Linear and
        # the maximum live in the torch prologue; the Softplus stays fused in
        # Triton on top of the Linear result.
        lin = self.linear1(x)
        lin = torch.maximum(lin, torch.zeros_like(lin)).contiguous()

        M, N = lin.shape
        out = torch.empty((M, N), device=lin.device, dtype=lin.dtype)

        BLOCK_M = 64
        BLOCK_N = 64
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _fused_linear_softplus[grid](
            lin, out,
            M, N,
            lin.stride(0), lin.stride(1),
            out.stride(0), out.stride(1),
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
        )
        return out
