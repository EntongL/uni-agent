import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argmax_dim1_tanh_kernel(x_ptr, out_ptr,
                             C, H, W,
                             BLOCK: tl.constexpr):
    # Reference: x = torch.argmax(x, dim=1, keepdim=True); x = nn.Tanh()(x)
    # x has shape (N, C, H, W). argmax over dim=1 (size C) -> index, keepdim ->
    # (N, 1, H, W). Then tanh. We reduce over dim=1 (stride H*W) to get the
    # first-occurrence argmax index, then apply tanh = 2*sigmoid(2x)-1.
    # Fixed grid of 256 programs; each loops over its share of (b, h, w) rows.
    total = tl.num_programs(0)
    pid = tl.program_id(0)

    HW = H * W
    nrow = HW // BLOCK

    # iterate over global row indices in steps of total
    for r in tl.range(pid, HW, total):
        b = r // nrow
        rem = r - b * nrow
        h = rem // W
        w0 = rem - h * W

        w = w0 + tl.arange(0, BLOCK)
        wmask = w < W

        # reduction axis = dim=1 (size C), stride HW
        k = tl.arange(0, C)
        ptrs = x_ptr + b * (C * HW) + k * HW + h * W + w
        mask = (k < C) & wmask

        vals = tl.load(ptrs, mask=mask, other=float("-inf"))
        maxval = tl.max(vals, axis=0)
        eq = (vals == maxval) & mask
        first_k = tl.min(tl.where(eq, k, C), axis=0)

        idx_f = first_k.to(tl.float32)
        sig = tl.sigmoid(2.0 * idx_f)
        out = 2.0 * sig - 1.0
        out = out.to(out_ptr.dtype.element_ty)

        optr = out_ptr + b * HW + h * W + w
        tl.store(optr, out, mask=wmask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        N, C, H, W = shape[0], shape[1], shape[2], shape[3]
        out = torch.empty((N, 1, H, W), dtype=x.dtype, device=x.device)

        BLOCK = 128
        _argmax_dim1_tanh_kernel[(256,)](x, out, C, H, W, BLOCK=BLOCK)
        return out
