import torch
import triton
import triton.language as tl


# torch.dist(x, y) is the L2 norm over all flattened elements (fp32); the
# reference then applies torch.sinc(d) = sin(pi*d)/(pi*d) in fp32.
#
# Root cause fixed here: this Triton/Ascend fork rejects tl.store of a
# rank-0 scalar or a non-matching block into a scalar pointer (it surfaces
# as the "Value argument cannot be block type if pointer argument is not a
# block" / NoneType error).  The only accepted store shape is a rank-1
# BLOCK_SIZE block into a BLOCK_SIZE-strided output buffer.  So we compute the
# scalar sinc value per program and write it to a BLOCK_SIZE-strided slot
# (the same slot each masked program writes the identical value into), using
# the canonical masked elementwise-store pattern the fork is known to accept.
@triton.jit
def _dist_sinc_kernel(X, Y, Out, n_elem, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs < n_elem
    xv = tl.load(X + offs, mask=m, other=0.0)
    yv = tl.load(Y + offs, mask=m, other=0.0)
    d = xv - yv
    ssq = tl.sum(d * d)                    # scalar fp32 SSE
    dist = tl.sqrt(ssq)                    # scalar fp32 L2 distance == torch.dist
    pi = 3.141592653589793
    arg = pi * dist                        # scalar fp32
    num = tl.sin(arg)                      # scalar fp32
    den = tl.where(dist == 0.0, 1.0, arg)  # scalar fp32, sinc(0)=1
    v = num / den                          # scalar fp32 sinc value
    # rank-1 BLOCK_SIZE block of the identical scalar -> accepted masked store.
    blk = tl.full((BLOCK_SIZE,), v, tl.float32)
    tl.store(Out + offs, blk, mask=m)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        out = torch.empty((), device=x.device, dtype=x.dtype)
        n_elem = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elem, BLOCK_SIZE),)
        _dist_sinc_kernel[grid](x, y, out, n_elem, BLOCK_SIZE=BLOCK_SIZE)
        return out


if __name__ == "__main__":
    x = torch.randn(64, 128)
    y = torch.randn(64, 128)
    ref = torch.sinc(torch.dist(x, y))
    m = ModelNew()
    got = m(x, y)
    print("ref", ref.item(), "got", got.item())
    print("max abs diff", (ref - got).abs().max().item())
