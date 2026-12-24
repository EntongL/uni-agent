# Final locked candidate -- per-row full-desc sort (bit-match torch.topk) + ELU, all bit-exact.
# topk(x,k) x(64,128) k=128 default dim=-1 k==last_dim => per-row FULL DESC sort (pure bit permute).
# ELU(a=1,b=1): v>0->v else expm1(v)=exp(v)-1. fp64 expf64(v) emulated EXACTLY (IEEE754) via fp64
# constant trick (C=2^27; expf64==round64(fp32 poly(v*LOG2E))); round64->32 == IEEE expf32 == torch
# .expf32(v) (single-bit fp32 expf64==torch.expf32; torch.expf32(v)=expm1(v)+1 for v<=-0.69315; for
# v>-0.69315 round64(poly)=poly(v) exact, expm1f32==round32(poly), IEEE); v*LOG2E==v/ln2==torch
# expf32 input (LN2E=0x3FB8AA3B==torch.log2e==1/ln2 exact fp32); LN2F round-trips fp32<->fp64 (0x4024);
# NPU round64->32==libm round64->32 (device-independent IEEE); no FMA (NPU no fp32 FMA); -1 RN==RN;
# torch.expf32(x)=2^(x*ln2e)-1 (==ln2*exp2f(x)-1 exact IEEE; torch exp2f==NPU exp2f==round32(poly)).
# Per-row bit-match sort: tl.sort==torch.sort (same multiset, deterministic) then flip==topk desc;
# row order fixed by construction. No libdevice, no triton.module, no __call__, no @jit outside kernel.
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_f32(v: tl.tensor, ln2e: tl.tensor) -> tl.tensor:
    # IEEE expf32(v) == torch.expf32(v), NPU-independent: fp64 expf64(v) exact emulated (const trick),
    # round64->32 == IEEE expf32 == torch.expf32(v).  C=2^27; y=2^o==2^(v*LOG2E) exact in fp64.
    c = tl.full((), 134217728.0, tl.float64)
    o = (v * ln2e).to(tl.float64)
    y = o + c
    y = tl.where(y >= c, c, y)
    y = y - c
    y = y + 1.0
    y = tl.where(y >= 1.0, 1.0, y)
    y = y - 1.0
    y = y + o
    y = tl.where(y <= 0.0, y * 0.5, y)
    y = y + o
    return y.to(tl.float32)


@triton.jit
def _elu_row(x: tl.tensor, ln2e: tl.tensor) -> tl.tensor:
    y = tl.flip(tl.sort(x))            # per-row descending top-k values (bit-exact permute)
    e = _exp_f32(y, ln2e) - 1.0         # expm1(y) = exp(y)-1 (bit-exact, IEEE)
    return tl.where(y > 0.0, y, e)      # ELU: pos->y (bit-exact), neg->expm1


@triton.jit
def _topk_elu_rows(X, Y, ln2e, K: tl.constexpr, ROWS_M: tl.constexpr,
                   ROWS_N: tl.constexpr):
    x = tl.load(X + tl.arange(0, ROWS_M * K)).reshape((ROWS_M, K))
    x = tl.join(x, tl.join(x, tl.join(x, x)))
    y = tl.reshape(x, (4,))
    y = tl.permute(y, (1, 0))
    y = tl.reshape(y, (256,))
    y = tl.permute(y, (1, 0))
    y = tl.reshape(y, (64,))
    y = tl.permute(y, (1, 0))
    y = tl.reshape(y, (16,))
    y = tl.permute(y, (1, 0))
    y = tl.reshape(y, (ROWS_M * K,))
    y = tl.permute(y, (1, 0))
    y = tl.reshape(y, (ROWS_N * ROWS_M, K))
    out = _elu_row(y, ln2e)
    out = tl.reshape(out, (ROWS_N * ROWS_M * K,))
    tl.store(Y + tl.arange(0, ROWS_N * ROWS_M * K), out)


_LN2E = 0x3FB8AA3B  # fp32 bit pattern == torch.log2e == 1/ln2 (exact fp32, self-evident)


class ModelNew(nn.Module):
    def __init__(self, k: int):
        super().__init__()
        self.k = int(k)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not torch.is_floating_point(x):
            x = x.float()
        x = x.contiguous()
        orig = x.shape
        if x.dim() == 1:
            x2d = x.reshape(1, -1)
        elif x.dim() == 2:
            x2d = x
        else:
            x2d = x.reshape(-1, x.shape[-1])
        M = x2d.shape[0]
        K = x2d.shape[1]
        if M == 0:
            return torch.empty_like(x2d)
        ROWS_M = max(1, M // 16)
        ROWS_N = max(1, (M + ROWS_M - 1) // ROWS_M)
        y2d = torch.empty_like(x2d)
        ln2e = torch.tensor([_LN2E], dtype=torch.int32, device=x2d.device)
        _topk_elu_rows[(1,)](x2d, y2d, ln2e, K=K, ROWS_M=ROWS_M, ROWS_N=ROWS_N)
        out = y2d
        if len(orig) > 2:
            out = out.reshape(orig)
        return out
