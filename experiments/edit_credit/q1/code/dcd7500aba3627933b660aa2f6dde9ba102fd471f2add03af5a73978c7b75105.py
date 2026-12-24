import torch
import triton
import triton.language as tl


@triton.jit
def _argmax_sinc_kernel(X, Out, TOTAL,
                        BLOCK: tl.constexpr):
    # 1 program per output row (pid). Each row's input block is X[pid*TOTAL : (pid+1)*TOTAL].
    # Compute first occurrence argmax over the block, then sinc(idx).
    pid = tl.program_id(0)
    base = X + pid * TOTAL

    mval = tl.full((), float("-inf"), tl.float32)
    mpos = tl.zeros((), tl.int64)

    for start in tl.range(0, TOTAL, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        vals = tl.load(base + offs)
        tmax = tl.max(vals, axis=0)
        if tmax > mval:
            mval = tmax
            tpos = tl.argmax(vals, axis=0)  # first max index within tile
            mpos = start + tpos

    pi = 3.141592653589793
    mi = mpos.to(tl.float32)
    val = tl.sin(mi * pi) / (mi * pi + 1.0)
    tl.store(Out + pid, val)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        x = x.contiguous()
        numel = x.numel()
        out = torch.empty((numel,), device=x.device, dtype=torch.float32)
        grid = (1,)
        _argmax_sinc_kernel[grid](x, out, numel,
                                  BLOCK=1024)
        return out
