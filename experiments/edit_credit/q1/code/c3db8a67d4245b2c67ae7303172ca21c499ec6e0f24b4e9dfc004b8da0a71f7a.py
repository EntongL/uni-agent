import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def softplus_fused_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x_vals = tl.load(X + offs, mask=mask)
    exp_x = tl.exp(x_vals)
    log_term = tl.log(1.0 + exp_x)
    result = tl.where(x_vals > 20.0, x_vals, log_term)
    tl.store(OUT + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x_contig = x.contiguous()
        orig_shape = x_contig.shape
        x_flat = x_contig.view(-1)
        n = x_flat.numel()
        out_flat = torch.empty((n,), dtype=x_flat.dtype, device=x_flat.device)
        BS = 256
        grid = (triton.cdiv(n, BS),)
        softplus_fused_kernel[grid](x_flat, out_flat, n, BLOCK_SIZE=BS)
        return out_flat.view(orig_shape)
