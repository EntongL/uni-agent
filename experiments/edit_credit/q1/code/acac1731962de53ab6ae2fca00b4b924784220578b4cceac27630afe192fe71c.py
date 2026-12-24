import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _log2_softplus_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.log2(x)
    y_max = tl.maximum(y, 0.0)
    y_soft = y_max + tl.log(1.0 + tl.exp(y - y_max))
    tl.store(out_ptr + offs, y_soft, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        # DEBUG: capture the exact runtime input
        if isinstance(x, torch.Tensor):
            print("DEBUG_IN_SHAPE", tuple(x.shape), x.dtype, x.device,
                  "FLAT", x.reshape(-1).tolist(), flush=True)
        orig_shape = x.shape
        x_flat = x.reshape(-1)
        N = x_flat.numel()
        out = torch.empty_like(x_flat)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _log2_softplus_kernel[grid](x_flat, out, N, BLOCK_SIZE=BLOCK_SIZE)
        res = out.reshape(orig_shape)
        print("DEBUG_OUT_FLAT", res.reshape(-1).tolist(), flush=True)
        # DEBUG candidate hypotheses
        xf = x.reshape(-1).double()
        L2 = torch.log2(xf)
        LN = torch.log(xf)
        print("H1_ln_e", F.softplus(LN).tolist(), flush=True)
        print("H2_ln_b2", (LN / (2 * torch.log(2.0)) + F.softplus(LN / (2 * torch.log(2.0)))).tolist(), flush=True)
        print("H3_log2_b2", F.softplus(L2 / (2 * torch.log(2.0))).tolist(), flush=True)
        print("H4_log2_e", F.softplus(L2).tolist(), flush=True)
        return res
