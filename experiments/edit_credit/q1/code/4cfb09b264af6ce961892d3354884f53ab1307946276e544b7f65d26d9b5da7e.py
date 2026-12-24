import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_index_select_kernel(X, IDX, OUT,
                             batch_size, half, num_idx,
                             BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)

    # rm -> batch row, rn -> index index
    idx = tl.load(IDX + rn).to(tl.int32)
    a = tl.load(X + rm[:, None] * (2 * half) + idx[None, :])
    b = tl.load(X + rm[:, None] * (2 * half) + idx[None, :] + half)

    res = a * tl.sigmoid(b)

    out_ptr = OUT + rm[:, None] * num_idx + rn[None, :]
    tl.store(out_ptr, res)


class ModelNew(nn.Module):
    def __init__(self, input_size, dim, index_size):
        super().__init__()
        self.input_size = input_size
        self.dim = dim
        self.index_size = index_size
        self.half = input_size // 2
        self.index = nn.Parameter(torch.tensor(range(index_size)), requires_grad=False)

    def forward(self, x):
        x = x.contiguous()
        batch_size = x.shape[0]
        num_idx = self.index.shape[0]
        half = self.half

        out = torch.empty((batch_size, num_idx), dtype=x.dtype, device=x.device)

        BM = 32
        BN = 16
        grid = (triton.cdiv(batch_size, BM), triton.cdiv(num_idx, BN))
        _glu_index_select_kernel[grid](x, self.index, out, batch_size, half, num_idx, BM=BM, BN=BN)
        return out
