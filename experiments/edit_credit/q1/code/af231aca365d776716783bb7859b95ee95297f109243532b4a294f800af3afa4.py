import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tsign(v):
    return tl.where(v > 0, 1.0, tl.where(v < 0, -1.0, 0.0))


@triton.jit
def _fused_sign_bias_kernel(X, W, B, out, N,
                            NPROG: tl.constexpr,
                            TILE: tl.constexpr,
                            FULL: tl.constexpr):
    pid = tl.program_id(0)
    # Full dot product over N: every program computes the same scalar.
    offs_full = tl.arange(0, FULL)
    mfull = offs_full < N
    x = tl.load(X + offs_full, mask=mfull, other=0.0)
    w = tl.load(W + offs_full, mask=mfull, other=0.0)
    w = _tsign(w)
    dot = tl.sum(x * w, axis=0)

    # Each program owns one tile of the bias/output.
    offs_t = tl.arange(0, TILE)
    idx = pid * TILE + offs_t
    mtile = idx < N
    b = tl.load(B + idx, mask=mtile)
    b = _tsign(b)
    tl.store(out + idx, dot + b, mask=mtile)


class ModelNew(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.param_dict = nn.ParameterDict(
            {
                "weight": nn.Parameter(torch.randn(input_size, requires_grad=True)),
                "bias": nn.Parameter(torch.randn(input_size, requires_grad=True)),
            }
        )
        self.input_size = input_size

    def forward(self, x):
        N = self.input_size
        x = x.contiguous()
        weight = self.param_dict["weight"].contiguous()
        bias = self.param_dict["bias"].contiguous()

        out = torch.empty(N, device=x.device, dtype=x.dtype)

        FULL = triton.next_power_of_2(N)
        TILE = 128
        if FULL < TILE:
            TILE = FULL
        NPROG = triton.cdiv(N, TILE)
        _fused_sign_bias_kernel[(NPROG,)](x, weight, bias, out, N,
                                          NPROG=NPROG, TILE=TILE, FULL=FULL)
        return out
