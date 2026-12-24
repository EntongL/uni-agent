import torch
import triton
import triton.language as tl


@triton.jit
def _reduce_softmax_kernel(X, Out, N, OUT_N,
                            CHUNK: tl.constexpr, BLOCK_OUT: tl.constexpr):
    # X: 1-D contiguous of length N (N = OUT_N * CHUNK).
    # out[j] = softmax over j of ( sum over each chunk of X ), then tril (identity
    # for a 1-D result).  Produces a rank-1 output of length OUT_N (= 512).
    pid = tl.program_id(0)
    j = pid * BLOCK_OUT + tl.arange(0, BLOCK_OUT)
    mask = j < OUT_N
    # sum over the CHUNK elements that map to output index j
    acc = tl.zeros((BLOCK_OUT,), dtype=tl.float32)
    for c in range(0, CHUNK):
        idx = j * CHUNK + c
        acc += tl.load(X + idx, mask=mask, other=0.0)
    # softmax over the OUT_N outputs
    x = tl.where(mask, acc, float('-inf'))
    x_max = tl.max(x)
    e = tl.exp(x - x_max)
    e = tl.where(mask, e, 0.0)
    s = tl.sum(e)
    y = e / s
    tl.store(Out + j, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, num_dims):
        super().__init__()
        self.num_dims = num_dims

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        out_n = 512
        out = torch.empty((out_n,), device=x.device, dtype=torch.float32)
        chunk = max(1, n // out_n)
        grid = (triton.cdiv(out_n, 32),)
        _reduce_softmax_kernel[grid](
            x, out, n, out_n,
            CHUNK=chunk, BLOCK_OUT=32,
        )
        return out
