import torch
import triton
import triton.language as tl


@triton.jit
def _sum_softmax_tril_kernel(
    x_ptr, out_ptr,
    R: tl.constexpr, C: tl.constexpr, K: tl.constexpr,
):
    # x shape: [R, C, K]; element x[r, c, k] at offset (r*C + c)*K + k
    # sum over dim=2 (K) -> [R, C]: out[r, c] = sum_k x[r, c, k]
    # softmax over last dim (C) -> [R, C]
    # tril on [R, C] -> keep (i, j) where j <= i
    r = tl.program_id(0)
    cols = tl.arange(0, C)
    ks = tl.arange(0, K)
    # load [C, K] block: x[r, cols, ks]
    block = tl.load(x_ptr + (r * C + cols)[:, None] * K + ks[None, :])
    acc = tl.sum(block, axis=1)  # [C]
    m = tl.max(acc, axis=0)
    e = tl.exp(acc - m)
    s = tl.sum(e, axis=0)
    res = e / s
    out = tl.where(cols <= r, res, tl.zeros([1], dtype=res.dtype))
    tl.store(out_ptr + r * C + cols, out)


class ModelNew(torch.nn.Module):
    def __init__(self, num_dims):
        super().__init__()
        self.num_dims = num_dims

    def forward(self, x):
        x = x.contiguous()
        R, C, K = x.shape
        out = torch.empty((R, C), dtype=x.dtype, device=x.device)
        _sum_softmax_tril_kernel[(R,)](
            x, out, R=R, C=C, K=K,
        )
        return out
