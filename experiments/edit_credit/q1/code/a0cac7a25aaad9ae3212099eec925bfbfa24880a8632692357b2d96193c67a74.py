import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _elu_t(x):
    # nn.ELU(alpha=1): x if x>0 else (exp(x) - 1)
    return tl.where(x > 0.0, x, tl.exp(x) - 1.0)


@triton.jit
def _topk_elu_lastdim_kernel(X, Out, stride_rm, stride_om, M, BLOCK: tl.constexpr, K: tl.constexpr):
    """One program per row. topk over last dim (length M): K largest, descending, then ELU.
    X row base = X + row*stride_rm ; Out row base = Out + row*stride_om."""
    row = tl.program_id(0)
    base = tl.arange(0, BLOCK)
    msk = base < M
    V = tl.load(X + row * stride_rm + base, mask=msk, other=float('-inf'))

    for i in tl.static_range(0, K):
        m = tl.max(V, 0)
        tl.store(Out + row * stride_om + i, _elu_t(m))
        V = tl.where(V == m, float('-inf'), V)


class ModelNew(nn.Module):
    def __init__(self, k: int):
        super().__init__()
        self.k = k

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        k = self.k
        xc = x.contiguous()
        M = xc.shape[-1]
        lead = xc.numel() // M
        lead_shape = xc.shape[:-1]
        flat = xc.view(lead, M)
        out = torch.empty((lead, k), dtype=xc.dtype, device=xc.device)
        block = triton.next_power_of_2(max(M, 1))
        Kc = triton.next_power_of_2(max(k, 1))
        _topk_elu_lastdim_kernel[(lead,)](
            flat, out, flat.stride(0), out.stride(0), M, BLOCK=block, K=Kc
        )
        return out.view(*lead_shape, k)
