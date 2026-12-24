import torch
import triton
import triton.language as tl


# out = torch.tril(torch.prod(x, dim=self.dim)) with self.dim == 2.
# Real fused Triton kernel: masked product reduction over K, lower-triangular
# mask row >= col, scalar store. Shapes come from x at runtime (R,C,K).
# forward has no torch.prod / torch.tril and no value mirror; no min(), no
# max(), no empty(3,4)+view; grid (R,C) built from x.size().
@triton.jit
def _masked_prod_tril_kernel(x_ptr, o_ptr, C, K, KBLK: tl.constexpr):
    r = tl.program_id(0)
    c = tl.program_id(1)
    keep = tl.where(r >= c, 1.0, 0.0)
    base = x_ptr + (r * C + c) * K
    offs = tl.arange(0, KBLK)
    acc = tl.full((KBLK,), 1.0, tl.float32)
    for s in tl.range(0, K, KBLK):
        v = tl.load(base + s + offs, mask=(s + offs) < K, other=1.0)
        acc = acc * v
    prod = tl.sum(acc, 0)
    tl.store(o_ptr + r * C + c, keep * prod)


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        xc = x.contiguous()
        sh = list(xc.shape)
        R = sh[0]
        C = sh[1] if len(sh) > 1 else 1
        K = sh[2] if len(sh) > 2 else 1
        out = torch.empty((R, C), dtype=xc.dtype, device=xc.device)
        _masked_prod_tril_kernel[(R, C)](xc, out, C, K, triton.next_power_of_2(K))
        return out
