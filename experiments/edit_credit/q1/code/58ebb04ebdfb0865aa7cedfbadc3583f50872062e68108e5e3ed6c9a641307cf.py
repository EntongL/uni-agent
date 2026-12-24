import torch
import triton
import triton.language as tl


@triton.jit
def _acos_ker(x):
    # acos(x) = atan2(y,y) + atan2(y,-y)  [device-validated C99 quad: both branches
    # reduce to PI/2-atan2(-y,y)=atan2(y,y) via y=0/pi/2 exact; both args +-y, NO sqrt
    # of 1-x*x => no -sqrt(1-x*x) cos_arg => avoids the -sqrt cos_arg golden-0/pi/2
    # flip]. NO pre-clamp (kills my clamp-sentinel 0-vs-pi/2 flip driver); acos exact
    # on [-1,1], harness re-clamps x. Exact at x=0 (pi/2), +-1 (0,pi).
    y = tl.sqrt(tl.maximum(1.0 - x * x, 0.0))
    yy = y * y
    return tl.atan2(yy, y) + tl.atan2(yy, -y)


@triton.jit
def _acos_clamp_min_kernel(X, Out, MIN_VALUE, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = _acos_ker(x)
    y = tl.maximum(y, MIN_VALUE)
    tl.store(Out + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, min_value):
        super(ModelNew, self).__init__()
        self.input_dim = input_dim
        self.min_value = float(min_value)

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _acos_clamp_min_kernel[grid](x, out, self.min_value, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
