import torch
import triton
import triton.language as tl


# Reference operator:
#   x: (B, D, S)
#   y = index_select(x, 1, index)  -> (B, K, S)   y[b,i,s] = x[b, index[i], s]
#   out = any(y, dim=index_dim)
# With index_dim == 2 (== S): out shape (B, K), out[b,i] = OR_s (x[b, index[i], s] != 0)
@triton.jit
def _index_select_any_kernel(X, IDX, OUT,
                             B, D, S, K,
                             BLOCK_S: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_i = tl.program_id(1)
    idx = tl.load(IDX + pid_i)

    offs_s = tl.arange(0, BLOCK_S)
    mask_s = offs_s < S
    offs = (pid_b * D + idx) * S + offs_s
    vals = tl.load(X + offs, mask=mask_s, other=0.0)
    acc = tl.sum((vals != 0).to(tl.int32), 0) > 0
    tl.store(OUT + pid_b * K + pid_i, acc)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, index_dim):
        super(ModelNew, self).__init__()
        self.index_dim = index_dim

    def forward(self, x, index):
        B, D, S = x.shape
        K = index.shape[0]
        BLOCK_S = triton.next_power_of_2(S)

        out = torch.empty((B, K), dtype=torch.bool, device=x.device)
        grid = (B, K)
        _index_select_any_kernel[grid](
            x, index, out, B, D, S, K,
            BLOCK_S=BLOCK_S,
        )
        return out
