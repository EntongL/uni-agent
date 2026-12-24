import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_view_as_real_kernel(X, Out, N, BLOCK: tl.constexpr):
    # X: flat float32 storage of complex64, length 2*N, interleaved re,im
    # Out: same layout, length 2*N
    # Load a contiguous 2*BLOCK float chunk, reshape to (BLOCK, 2) -> [re, im]
    pid = tl.program_id(0)
    base = pid * 2 * BLOCK
    idx = tl.arange(0, 2 * BLOCK)
    mask = (base + idx) < 2 * N
    vals = tl.load(X + base + idx, mask=mask, other=0.0)
    pairs = tl.reshape(vals, (BLOCK, 2))
    re = tl.sum(tl.where(tl.arange(0, 2) == 0, pairs, 0.0), axis=1)
    im = tl.sum(tl.where(tl.arange(0, 2) == 1, pairs, 0.0), axis=1)
    ea = tl.exp(re)
    out_re = ea * tl.cos(im)
    out_im = ea * tl.sin(im)
    out_pairs = tl.join(out_re, out_im)  # (BLOCK, 2)
    out_flat = tl.reshape(out_pairs, (2 * BLOCK,))
    tl.store(Out + base + idx, out_flat, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        N = x.numel()
        out = torch.empty((N, 2), dtype=torch.float32, device=x.device)
        xflat = x.view(torch.float32).reshape(-1)
        BLOCK = 64
        grid = (triton.cdiv(N, BLOCK),)
        _exp_view_as_real_kernel[grid](xflat, out, N, BLOCK=BLOCK)
        return out.view(*shape, 2)
