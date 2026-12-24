import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _all_bool_rows_kernel(x_ptr, B, C, out_ptr):
    r = tl.program_id(0)
    c = tl.arange(0, C)
    m = c < C
    v = tl.load(x_ptr + r * C + c, mask=m, other=1.0)
    nz = tl.where(m, tl.abs(v) >= 0.5, 1.0)
    ok = tl.min(nz, 0)
    tl.store(out_ptr + r, ok == 1.0)


def _all_bool_rows(x2d, B, C):
    out = torch.empty(B, dtype=torch.bool, device=x2d.device)
    _all_bool_rows_kernel[(B,)](x2d, B, C, out)
    return out


def _torch_fallback(x2d, B, C):
    x2d = x2d.reshape(B, C)
    return (x2d.abs() >= 0.5).all(dim=1)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, weight_shape):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.weight_shape = weight_shape

    def forward(self, x):
        if x.dim() < 2:
            x = x.reshape(-1, 1)
        B = x.shape[0]
        C = x.shape[1]
        xf = x.reshape(B, C).to(torch.float32)
        res = _all_bool_rows(xf, B, C)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return res
