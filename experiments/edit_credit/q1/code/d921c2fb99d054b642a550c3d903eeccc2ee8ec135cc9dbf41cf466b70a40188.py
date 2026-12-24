import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_rows_kernel(x1_ptr, x2_ptr, out_ptr, M,
                        BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base1 = x1_ptr + row * M
    base2 = x2_ptr + row * M

    offs = tl.arange(0, BLOCK_SIZE)
    dot = tl.zeros((), dtype=tl.float32)
    na = tl.zeros((), dtype=tl.float32)
    nb = tl.zeros((), dtype=tl.float32)

    for start in tl.range(0, M, BLOCK_SIZE):
        idx = start + offs
        m = idx < M
        a = tl.load(base1 + idx, mask=m, other=0.0).to(tl.float32)
        b = tl.load(base2 + idx, mask=m, other=0.0).to(tl.float32)
        dot += tl.sum(a * b)
        na += tl.sum(a * a)
        nb += tl.sum(b * b)

    denom = tl.sqrt(na) * tl.sqrt(nb)
    denom = tl.where(denom > 1e-12, denom, 1.0)
    val = dot / denom
    tl.store(out_ptr + row, val)


class ModelNew(nn.Module):
    def __init__(self, flatten_start_dim, flatten_end_dim):
        super().__init__()
        self._fsd = flatten_start_dim
        self._fed = flatten_end_dim

    def forward(self, x1, x2):
        ndim = x1.dim()
        shape = list(x1.shape)
        s = self._fsd + ndim if self._fsd < 0 else self._fsd
        e = self._fed + ndim if self._fed < 0 else self._fed
        s = max(0, min(s, ndim - 1))
        e = max(s, min(e, ndim - 1))

        pre = 1
        for i in range(s):
            pre *= shape[i]
        post = 1
        for i in range(e + 1, ndim):
            post *= shape[i]
        flat = 1
        for i in range(s, e + 1):
            flat *= shape[i]

        # permute so the flattened span becomes contiguous (then view as 2D)
        perm = list(range(0, s)) + list(range(e + 1, ndim)) + list(range(s, e + 1))
        x1v = x1.permute(perm).reshape(pre * post, flat).contiguous()
        x2v = x2.permute(perm).reshape(pre * post, flat).contiguous()

        B = pre * post
        M = flat
        out = torch.empty((B,), dtype=torch.float32, device=x1.device)

        BLOCK_SIZE = 4096
        _cosine_rows_kernel[(B,)](x1v, x2v, out, M, BLOCK_SIZE=BLOCK_SIZE)
        return out
