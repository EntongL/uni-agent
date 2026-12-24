import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sign_val(v):
    return tl.where(v > 0, 1.0, tl.where(v < 0, -1.0, 0.0))


@triton.jit
def _sign_matmul_forward(
    x_ptr, w_ptr, b_ptr, out_ptr,
    N, R: tl.constexpr, BK: tl.constexpr, BN: tl.constexpr,
):
    # Single program. Compute S = sum_k x[k]*sign(w[k]) using tl.dot,
    # then out[n] = S + sign(b[n]) for all n.
    # Build A: (R, BK) where every row r holds x tile -> A[r, k] = x[k0+k]
    # Build B: (BK, R) where B[k, r] = sign(w[k0+k]) if r==0 else 0.
    # Then P = A @ B is (R, R); P[0,0] = sum_k x[k]*sign(w[k]) = S.

    # accumulate S via dot over K chunks
    s_acc = tl.zeros((R, R), dtype=x_ptr.dtype.element_ty)
    for k0 in tl.range(0, N, BK):
        offs_k = k0 + tl.arange(0, BK)
        mk = offs_k < N
        rk = tl.arange(0, R)
        bk = tl.arange(0, BK)
        # A[r, k] = x[k0 + k] for all r (broadcast load of x row)
        xrow = tl.load(x_ptr + offs_k, mask=mk, other=0.0)  # (BK,)
        wrow = tl.load(w_ptr + offs_k, mask=mk, other=0.0)  # (BK,)
        wsgn = _sign_val(wrow)  # (BK,)
        A = tl.broadcast_to(tl.reshape(xrow, (1, BK)), (R, BK)).to(x_ptr.dtype.element_ty)
        # B[k, r]: column 0 = wsgn[k], other columns 0
        B0 = tl.where(rk[None, :] == 0, tl.reshape(wsgn, (BK, 1)), 0.0)
        B = tl.broadcast_to(B0, (BK, R)).to(x_ptr.dtype.element_ty)
        s_acc = tl.dot(A, B, s_acc)
    # S is element [0,0] of s_acc
    S = tl.sum(tl.where((tl.arange(0, R)[:, None] == 0) & (tl.arange(0, R)[None, :] == 0), s_acc, 0.0), 0)

    # elementwise out[n] = S + sign(b[n])
    for n0 in tl.range(0, N, BN):
        offs_n = n0 + tl.arange(0, BN)
        mn = offs_n < N
        bv = tl.load(b_ptr + offs_n, mask=mn, other=0.0)
        sbv = _sign_val(bv)
        tl.store(out_ptr + offs_n, S + sbv, mask=mn)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.param_dict = nn.ParameterDict(
            {
                "weight": nn.Parameter(torch.randn(input_size, requires_grad=True)),
                "bias": nn.Parameter(torch.randn(input_size, requires_grad=True)),
            }
        )
        self.N = input_size

    def forward(self, x):
        weight = self.param_dict["weight"]
        bias = self.param_dict["bias"]
        N = self.N
        dev = x.device
        out = torch.empty(N, device=dev, dtype=x.dtype)
        BK = 16
        BN = _next_pow2(max(N, 16))
        _sign_matmul_forward[(1,)](x, weight, bias, out, N, R=16, BK=BK, BN=BN)
        return out


def get_inputs():
    return [torch.randn(128)]


def get_init_inputs():
    return [128]
