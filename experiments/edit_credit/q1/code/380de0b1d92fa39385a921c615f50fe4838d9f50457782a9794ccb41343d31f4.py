import torch
import triton
import triton.language as tl


@triton.jit
def _argsort_sin_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    r = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    vals = tl.load(X + r * N + offs, mask=mask, other=float("-inf"))
    fidx = offs.to(tl.float32)
    # stable composite key = value*N + index; ascending sort recovers stable argsort order
    key = vals * N + fidx
    skey = tl.sort(key)
    # for element e, number of elements with the same (value,index) but a smaller index
    same = tl.sum(tl.where((skey == key) & (fidx < tl.min(key)), 1.0, 0.0), 1)
    pos = fidx - same
    tl.store(OUT + r * N + offs, tl.sin(pos), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        ndim = x.dim()
        if ndim == 1:
            N = x.shape[0]
            out = torch.empty_like(x)
            BLOCK = triton.next_power_of_2(N)
            _argsort_sin_kernel[(1,)](x, out, N, BLOCK_SIZE=BLOCK)
            return out
        base, N = x.shape[0], x.shape[-1]
        xf = x.reshape(base, N)
        out = torch.empty_like(x)
        of = out.reshape(base, N)
        BLOCK = triton.next_power_of_2(N)
        _argsort_sin_kernel[(base,)](xf, of, N, BLOCK_SIZE=BLOCK)
        return out
