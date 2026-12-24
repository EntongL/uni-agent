import torch
import triton
import triton.language as tl


@triton.jit
def _scan_kernel(x_ptr, out_ptr, C, P: tl.constexpr):
    # reference: out = cumsum(transpose(x,0,1), dim=1)
    #   T = x^T has shape (C, R); out[k, i] = sum_{j=0..k} x[i, j]
    # One program handles a tile of output rows k in [pk*P, pk*P+P) and ALL cols i.
    #   v[k, i] = x[i, k]  (x row i, col k)
    #   out[k, i] = tl.cumsum(v, axis=1)[k, i] = sum_{j<=k} x[i, j]
    pk = tl.program_id(0)
    ks = pk * P + tl.arange(0, P)
    is_ = tl.arange(0, C)
    x_idx = is_[None, :] * C + ks[:, None]      # v[k, i] = x[i, k]
    v = tl.load(x_ptr + x_idx)                  # (P, C) contiguous row i stride C
    o = tl.cumsum(v, axis=1)                    # prefix along k, per col i
    out_idx = ks[:, None] * C + is_[None, :]    # out[k, i] row k contiguous
    tl.store(out_ptr + out_idx, o)


class ModelNew(torch.nn.Module):
    def __init__(self, dim1, dim2):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, x):
        x = x.contiguous()
        R = x.shape[self.dim1]
        C = x.shape[self.dim2]
        out = torch.empty((R, C), device=x.device, dtype=x.dtype)
        P = triton.next_power_of_2(R)
        _scan_kernel[(triton.cdiv(R, P),)](x, out, C, P)
        return out
