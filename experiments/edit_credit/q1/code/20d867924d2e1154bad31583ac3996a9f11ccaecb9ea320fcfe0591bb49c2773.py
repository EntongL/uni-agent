import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_index_select_kernel(X, IDX, OUT,
                                  M, N, Ksel,
                                  BLOCK_M: tl.constexpr, BLOCK_KSEL: tl.constexpr):
    row0 = tl.program_id(0) * BLOCK_M
    ks0 = tl.program_id(1) * BLOCK_KSEL

    offs_m = row0 + tl.arange(0, BLOCK_M)
    offs_k = ks0 + tl.arange(0, BLOCK_KSEL)

    mk_mask = offs_m < M
    sk_mask = offs_k < Ksel

    idx_sel = tl.load(IDX + offs_k, mask=sk_mask, other=0)  # [BKSEL] selected col ids

    # gather rows x selected-cols : X[m_i, idx_sel[k_j]]
    ptr = X + offs_m[:, None] * N + idx_sel[None, :]
    mask2d = mk_mask[:, None] & sk_mask[None, :]
    xv = tl.load(ptr, mask=mask2d, other=0.0)

    # softplus = log(1 + exp(xv))
    ev = tl.exp(xv)
    sp = tl.log(1.0 + ev)

    optr = OUT + offs_m[:, None] * Ksel + offs_k[None, :]
    tl.store(optr, sp, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, input_size, index_dim):
        super().__init__()
        self.input_size = input_size
        self.index_dim = index_dim

    def forward(self, x, index_tensor):
        M, N = x.shape
        Ksel = index_tensor.numel()
        out = torch.empty((M, Ksel), device=x.device, dtype=x.dtype)
        BLOCK_M = 16
        BLOCK_KSEL = max(1, triton.next_power_of_2(Ksel))
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(Ksel, BLOCK_KSEL))
        _softplus_index_select_kernel[grid](x, index_tensor, out, M, N, Ksel,
                                            BLOCK_M=BLOCK_M, BLOCK_KSEL=BLOCK_KSEL)
        return out
