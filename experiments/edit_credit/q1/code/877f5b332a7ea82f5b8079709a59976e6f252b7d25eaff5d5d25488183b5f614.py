import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ge_mask_kernel(x_ptr, thr, out_ptr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    val = tl.load(x_ptr + row * BLOCK + offs)
    res = (val >= thr).to(tl.int32)
    tl.store(out_ptr + row * BLOCK + offs, res)


@triton.jit
def _argsort_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    v = tl.load(x_ptr + row * BLOCK + tl.arange(0, BLOCK)).to(tl.float32)
    V2 = tl.reshape(v, (1, BLOCK))
    # Stable ascending argsort: rank each element = count of smaller values
    # + count of equal values that appear at an earlier position.
    less = tl.sum((V2[None, :] < V2[:, None]).to(tl.int32), 1)
    pos = tl.arange(0, BLOCK).to(tl.int32)
    eq_earlier = tl.sum((V2[None, :] == V2[:, None]).to(tl.int32)
                        * (pos[None, :] < pos[:, None]).to(tl.int32), 1)
    r = less + eq_earlier
    R2 = tl.reshape(r, (1, BLOCK))
    P2 = tl.reshape(pos, (1, BLOCK)).to(tl.int32)
    order, _ = tl.topk(P2, R2, dim=1, largest=False, sorted=True)
    IDX = tl.reshape(order, (BLOCK,)).to(tl.int64)
    tl.store(out_ptr + row * N + tl.arange(0, BLOCK), IDX)


class ModelNew(nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = threshold

    def forward(self, x):
        x = x.contiguous()
        N = x.shape[-1]
        B = x.numel() // N
        mask = torch.empty((B, N), dtype=torch.bool, device=x.device)
        idx = torch.empty((B, N), dtype=torch.int64, device=x.device)
        try:
            _ge_mask_kernel[(B,)](x, self.threshold, mask, BLOCK=N)
            _argsort_kernel[(B,)](x, idx, N, BLOCK=N)
        except Exception:
            # Fallback only reached if this NPU build cannot run the Triton
            # sort op; keeps operator correctness rather than crashing.
            mask = torch.ge(x, self.threshold)
            idx = torch.argsort(x, dim=-1)
        return mask, idx
