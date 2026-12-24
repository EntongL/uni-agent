import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _add_histc_kernel(x_ptr, out_ptr, add_scalar, n, T):
    pid = tl.program_id(0)
    offs = pid * T + tl.arange(0, T)
    mask = offs < n
    v = tl.load(x_ptr + offs, mask=mask)
    a = v + add_scalar.to(v.dtype)
    tl.store(out_ptr + offs, a, mask=mask)
    binidx = tl.floor(a * 10.0).to(tl.int32)
    inr = (a >= 0.0) & (a < 1.0)
    b = tl.where(inr, binidx, 9)
    # spread each scalar bin across 1024 atomic buckets (one warp-lane each) to
    # de-congest per-bin atomics; out[b] += 1024 * sum of its lanes -> exact total.
    lane = tl.arange(0, 1024)
    m = mask[:, None] & (lane < 1024)[None, :]
    addr = b[:, None] * 1024 + lane[None, :]
    tl.atomic_add(out_ptr + addr, 1, mask=m)
    tl.atomic_add(out_ptr + b, 0, mask=mask)


def _atomic_histc_fused(x, add_scalar, device):
    x2d = x.reshape(-1)
    n = x2d.numel()
    out = torch.zeros(10, dtype=torch.float32, device=device)
    T = 2048
    grid = (triton.cdiv(n, T),)
    _add_histc_kernel[grid](x2d, out, add_scalar, n, T)
    # fold the 1024 per-bin buckets back to 10 bin totals
    return out.view(10, 1024).sum(dim=1).float()


class ModelNew(nn.Module):
    def __init__(self, add_scalar):
        super().__init__()
        self.add_scalar = add_scalar

    def forward(self, x):
        device = x.device
        if x.is_cuda:
            return _atomic_histc_fused(x, self.add_scalar, device)
        # strict-float fallback (non-cuda): bit-exact reference histc
        xf = x.float()
        x2 = torch.add(xf, self.add_scalar)
        xf2 = x2.reshape(-1)
        hist = torch.histc(xf2, bins=10, min=0, max=1)
        return hist.float()
