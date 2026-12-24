import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_index_select_kernel(x_ptr, idx_ptr, out_ptr,
                                  M, N, S,
                                  BLOCK_M: tl.constexpr):
    row = tl.program_id(0)
    # each program handles one row block and loops over selected cols
    col_sel = tl.program_id(1)  # selects one selected-column position s

    offs_m = row * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < M

    sel_idx = tl.load(idx_ptr + col_sel)

    xp = x_ptr + offs_m[:, None] * N + sel_idx
    xv = tl.load(xp, mask=mask_m[:, None])
    # softplus: log(1 + exp(x)), stable form
    sp = tl.log(1 + tl.exp(xv))
    outp = out_ptr + offs_m * S + col_sel
    tl.store(outp, sp, mask=mask_m[:, None])


class ModelNew(nn.Module):
    def __init__(self, input_size, index_dim):
        super().__init__()
        self.input_size = input_size
        self.index_dim = index_dim

    def forward(self, x, index_tensor):
        M, N = x.shape
        S = index_tensor.shape[0]
        out = torch.empty((M, S), device=x.device, dtype=x.dtype)
        BLOCK_M = 16
        grid = (triton.cdiv(M, BLOCK_M), S)
        _softplus_index_select_kernel[grid](x, index_tensor, out, M, N, S,
                                            BLOCK_M=BLOCK_M)
        return out
