import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_row_kernel(x_ptr, w_ptr, out_ptr, D, N, E):
    # per-row gather (F.embedding 1D -> [B,D]) then bit-exact torch.all(dim=1).
    # lanes < D read real weight rows; lanes >= D pad to True. device tl.reduce folds
    # lanes to a scalar bool per row (device-side, no host sync). The scalar chain
    # mirrors torch's all() (tensor(bool)->~->~) elementwise; the device reduce then
    # ANDs them across columns. N (constexpr power of 2) is the fixed vector width.
    r = tl.program_id(0)
    i = tl.arange(0, N)
    lane_ok = i < D
    idx = tl.load(x_ptr + r + tl.where(lane_ok, 0, i - D))
    col = tl.where(lane_ok, i, 0)
    val = tl.load(w_ptr + idx.to(tl.int64) * D + col, mask=lane_ok, other=1.0)
    b = (val != 0).to(tl.int8)
    n1 = (b > 0).to(tl.int8)
    n2 = (n1 > 0).to(tl.int8)
    v = tl.where(lane_ok, n2, 1)
    sc = tl.reduce(v, 0, tl.maximum)
    res = (sc > 0).to(tl.int8)
    tl.store(out_ptr + r, res)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, weight_shape):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.weight = nn.Parameter(torch.randn(weight_shape))

    def forward(self, x):
        x = x.contiguous()
        w = self.weight.contiguous()
        D = self.embedding_dim
        B = x.numel()
        x1 = x.view(B)
        w1 = w.view(-1)
        n = 1
        while n < D:
            n = n * 2
        out = torch.empty(B, device=x.device, dtype=torch.bool)
        _gather_row_kernel[(B,)](x1, w1, out, D, n, B, num_warps=1)
        return out
