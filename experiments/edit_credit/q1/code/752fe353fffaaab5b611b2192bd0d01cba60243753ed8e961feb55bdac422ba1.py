import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _all_argmax_kernel(
    x_ptr, out_ptr,
    R: tl.constexpr, D: tl.constexpr, H: tl.constexpr, W: tl.constexpr,
    threshold: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # x: (R, D, H, W); out: (R, D, H, W)
    # For each (r, d): p = all(x[r, d, h, w] > threshold) over (h, w)
    #                  a = argmax over d' of p[r, d']   (first max)
    # out[r, d, h, w] = a  (broadcast over the (h, w) plane)
    r = tl.program_id(0)
    d = tl.program_id(1)

    # gather per-(r, d) predicate p
    p_vals = tl.zeros((D,), dtype=tl.float32)
    for d2 in range(0, D):
        base = x_ptr + ((r * D + d2) * H) * W
        all_ok = 1.0
        for s0 in range(0, H * W, BLOCK):
            offs = s0 + tl.arange(0, BLOCK)
            mask = offs < (H * W)
            vals = tl.load(base + offs, mask=mask, other=float('-inf'))
            ok = tl.min(tl.where(vals > threshold, 1.0, 0.0))
            all_ok = all_ok * ok
        p_vals = tl.where(d2 == d, all_ok, p_vals)

    # first-max argmax over d'
    max_val = tl.max(p_vals)
    a = tl.min(tl.where(p_vals == max_val, tl.arange(0, D), D))

    # broadcast a over the (H, W) plane of (r, d)
    out_base = out_ptr + (r * D + d) * H * W
    for s0 in range(0, H * W, BLOCK):
        offs = s0 + tl.arange(0, BLOCK)
        mask = offs < (H * W)
        tl.store(out_base + offs, a, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim, threshold_value, argmax_dim):
        super().__init__()
        self.threshold_value = threshold_value
        self.argmax_dim = argmax_dim

    def forward(self, x):
        shape = x.shape
        R = shape[0]
        D = shape[1]
        if len(shape) == 4:
            H, W = shape[2], shape[3]
        else:
            H, W = 1, shape[2]
        dev = x.device
        out = torch.empty((R, D, H, W), dtype=torch.int64, device=dev)

        _all_argmax_kernel[(R, D)](
            x, out,
            R=R, D=D, H=H, W=W,
            threshold=self.threshold_value,
            BLOCK=512,
            num_warps=4,
        )
        return out
