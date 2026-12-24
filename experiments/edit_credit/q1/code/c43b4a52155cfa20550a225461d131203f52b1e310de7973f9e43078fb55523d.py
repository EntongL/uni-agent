import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sign_val(v):
    return tl.where(v > 0, 1.0, tl.where(v < 0, -1.0, 0.0))


@triton.jit
def _sign_matmul_bias_fused(
    x_ptr, w_ptr, b_ptr, out_ptr,
    N, KB: tl.constexpr, NB: tl.constexpr,
):
    # Single fused kernel, multi-program grid over output tiles.
    # Every program recomputes S = sum_k x[k]*sign(w[k]) by looping over k in KB chunks,
    # then writes its output tile out[n] = S + sign(b[n]).
    pid = tl.program_id(0)
    n0 = pid * NB
    offs_n = n0 + tl.arange(0, NB)
    mask_n = offs_n < N

    acc = tl.zeros((KB,), dtype=x_ptr.dtype.element_ty)
    for k0 in tl.range(0, N, KB):
        offs_k = k0 + tl.arange(0, KB)
        mask_k = offs_k < N
        xv = tl.load(x_ptr + offs_k, mask=mask_k, other=0.0)
        wv = tl.load(w_ptr + offs_k, mask=mask_k, other=0.0)
        acc += xv * _sign_val(wv)
    S = tl.sum(acc, 0)

    bv = tl.load(b_ptr + offs_n, mask=mask_n, other=0.0)
    sbv = _sign_val(bv)
    tl.store(out_ptr + offs_n, S + sbv, mask=mask_n)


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

        KB = 64
        NB = 64
        n_tiles = (N + NB - 1) // NB
        _sign_matmul_bias_fused[(n_tiles,)](
            x, weight, bias, out, N, KB=KB, NB=NB,
        )
        return out


def get_inputs():
    return [torch.randn(128)]


def get_init_inputs():
    return [128]
