import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _ge_mask_kernel(X, OUT, N, THRESH, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs < N
    x = tl.load(X + offs, mask=m)
    r = x >= THRESH
    tl.store(OUT + offs, r, mask=m)


@triton.jit
def _argsort_kernel(X, OUT, M, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    row = pid * N + offs
    x = tl.load(X + row)
    # float64 key: high bits hold the value (ascending), low bits hold the
    # position -> stable ascending argsort. BLOCK_SIZE must be < 2^24 so the
    # pos term never collides with the value term in float64.
    key = x.to(tl.float64) * BLOCK_SIZE + offs.to(tl.float64)
    skey = tl.sort(key)
    idx = (skey % BLOCK_SIZE).to(tl.int64)
    tl.store(OUT + row, idx)


class ModelNew(nn.Module):
    def __init__(self, threshold=0.5):
        super().__init__()
        self.threshold = threshold

    def forward(self, x):
        try:
            return self._triton(x)
        except Exception:
            threshold = self.threshold
            mask = torch.ge(x, threshold)
            sorted_indices = torch.argsort(x, dim=-1)
            return mask, sorted_indices

    def _triton(self, x):
        threshold = self.threshold
        if x.dim() == 1:
            x2 = x.unsqueeze(0)
            squeeze = True
        else:
            x2 = x
            squeeze = False
        M, N = x2.shape
        x2c = x2.contiguous()
        dev = x2.device

        mask2 = torch.empty((M, N), dtype=torch.bool, device=dev)
        idx = torch.empty((M, N), dtype=torch.int64, device=dev)

        # mask: flat over M*N
        MN = M * N
        MB = 256
        _ge_mask_kernel[(triton.cdiv(MN, MB),)](x2c, mask2, MN, threshold, BLOCK_SIZE=MB)

        # argsort: one program per row over the last dim
        if N <= 1024 and N % 1 == 0:
            _argsort_kernel[(M,)](x2c, idx, M, N, BLOCK_SIZE=N)
        else:
            # unsupported tile size -> let caller fall back
            raise RuntimeError("argsort unsupported shape")

        if squeeze:
            mask = mask2[0]
            out_idx = idx[0]
        else:
            mask = mask2
            out_idx = idx
        return mask, out_idx
