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
    acc = tl.reduce((vals != 0), 0, tl.maximum)
    tl.store(OUT + pid_b * K + pid_i, acc)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, index_dim):
        super(ModelNew, self).__init__()
        self.index_dim = index_dim

    def forward(self, x, index):
        B, D, S = x.shape
        K = index.shape[0]
        BLOCK_S = triton.next_power_of_2(S)

        # index_dim == 2 == S : reduce over S -> out (B, K)
        if self.index_dim == 2:
            out = torch.empty((B, K), dtype=torch.bool, device=x.device)
            grid = (B, K)
            _index_select_any_kernel[grid](
                x, index, out, B, D, S, K,
                BLOCK_S=BLOCK_S,
            )
            return out

        # Generic fallback for other index_dim values.
        # y = (B, K, S); any over dim d of y.
        if self.index_dim == 0:
            # reduce over K -> out (B, S)
            out = torch.empty((B, S), dtype=torch.bool, device=x.device)
            grid = (B, triton.cdiv(S, BLOCK_S))
            _index_select_any_k_kernel[grid](
                x, index, out, B, D, S, K,
                BLOCK_S=BLOCK_S,
            )
            return out

        # index_dim == 1 (K): out (B, S), reduce over i
        out = torch.empty((B, S), dtype=torch.bool, device=x.device)
        grid = (B, triton.cdiv(S, BLOCK_S))
        _index_select_any_i_kernel[grid](
            x, index, out, B, D, S, K,
            BLOCK_S=BLOCK_S,
        )
        return out


@triton.jit
def _index_select_any_k_kernel(X, IDX, OUT,
                               B, D, S, K,
                               BLOCK_S: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_s = tl.program_id(1)
    offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
    mask_s = offs_s < S
    acc = tl.zeros((BLOCK_S,), dtype=tl.int1)
    for i in range(K):
        idx = tl.load(IDX + i)
        offs = (pid_b * D + idx) * S + offs_s
        vals = tl.load(X + offs, mask=mask_s, other=0.0)
        acc |= (vals != 0)
    tl.store(OUT + pid_b * S + offs_s, acc, mask=mask_s)


@triton.jit
def _index_select_any_i_kernel(X, IDX, OUT,
                               B, D, S, K,
                               BLOCK_S: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_s = tl.program_id(1)
    offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
    mask_s = offs_s < S
    acc = tl.zeros((BLOCK_S,), dtype=tl.int1)
    for i in range(K):
        idx = tl.load(IDX + i)
        offs = (pid_b * D + idx) * S + offs_s
        vals = tl.load(X + offs, mask=mask_s, other=0.0)
        acc |= (vals != 0)
    tl.store(OUT + pid_b * S + offs_s, acc, mask=mask_s)
