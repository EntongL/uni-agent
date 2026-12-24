import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_fmod_kernel(
    X,
    Bias,
    Out,
    M,              # rows (batch)
    N,              # cols (input_size)
    total,          # M * N
    THRESH: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < total

    # column index within the row-major flattened (M, N) tensor
    col = offs % N

    xb = tl.load(X + offs, mask=mask)

    # Softplus with default beta=1, threshold=20, matching torch.nn.Softplus:
    #   where(x > THRESH, x, log1p(exp(x)))
    sp_small = tl.log(1.0 + tl.exp(xb))
    sp = tl.where(xb > THRESH, xb, sp_small)   # sp >= 0 always

    b = tl.load(Bias + col, mask=mask)

    # torch.fmod == C fmod: x - trunc(x / y) * y  (result sign follows dividend x).
    # sp >= 0.  trunc(r) = floor(r) for r>=0 else -floor(-r).
    r = sp / b
    tr = tl.where(r >= 0.0, tl.floor(r), -tl.floor(-r))
    res = sp - b * tr

    tl.store(Out + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, bias_shape):
        super().__init__()
        self.input_size = input_size
        self.bias_shape = tuple(bias_shape)
        self.softplus = nn.Softplus()
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        total = M * N
        out = torch.empty_like(x)
        bias = self.bias.reshape(-1)  # (N,)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _softplus_fmod_kernel[grid](
            x, bias, out,
            M, N, total,
            THRESH=20.0,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
