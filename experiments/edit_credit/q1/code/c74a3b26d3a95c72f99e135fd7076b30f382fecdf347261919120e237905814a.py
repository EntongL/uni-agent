import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_gather_kernel(x_ptr, indices_ptr, out_ptr,
                        N, S, P,
                        BLOCK: tl.constexpr):
    # x shape: (M, N, S, P); gather along dim 1 (N)
    # indices shape: (M, K, S, P); out shape same as indices
    m = tl.program_id(0)
    k = tl.program_id(1)
    # flatten the (S, P) plane into a 1D index space of size S*P
    sp = S * P
    for off in range(0, sp, BLOCK):
        idx = off + tl.program_id(2) * 0 + tl.arange(0, BLOCK)
        mask = idx < sp
        # index into the (S, P) plane
        s_idx = idx // P
        p_idx = idx % P
        # gather index from indices[m, k, s_idx, p_idx]
        g = tl.load(indices_ptr + ((m * 10 + k) * S + s_idx) * P + p_idx,
                    mask=mask, other=0)
        # x[m, g, s_idx, p_idx] * 2.0
        val = tl.load(x_ptr + (m * N + g) * S * P + idx,
                      mask=mask, other=0.0) * 2.0
        tl.store(out_ptr + ((m * 10 + k) * S + s_idx) * P + p_idx, val,
                 mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, gather_dim, index_shape):
        super().__init__()
        self.input_shape = input_shape
        self.gather_dim = gather_dim
        self.index_shape = index_shape

    def forward(self, x, indices):
        M, N, S, P = self.input_shape
        K = self.index_shape[1]
        out = torch.empty(self.index_shape, device=x.device, dtype=x.dtype)
        BLOCK = 256
        sp = S * P
        num_blocks = (sp + BLOCK - 1) // BLOCK
        grid = (M, K, num_blocks)
        _mul_gather_kernel[grid](x, indices, out, N, S, P,
                                 BLOCK=BLOCK, num_warps=4)
        return out
