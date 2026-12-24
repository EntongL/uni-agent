import torch
import triton
import triton.language as tl


@triton.jit
def _triu_transpose_kernel(x, out,
                           batch_size, seq_len,
                           BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # out shape: (seq_len, batch_size, seq_len)
    # out[i][j][k] = x[j][i][k] if i >= k else 0
    i = tl.program_id(0)  # row index of output first dim (seq_len)
    j = tl.program_id(1)  # batch index

    # for fixed i,j, loop over k in [0, seq_len)
    k_block_start = tl.program_id(2) * BLOCK_N
    offs_k = k_block_start + tl.arange(0, BLOCK_N)
    mask_k = offs_k < seq_len

    # read x[j][i][offs_k]
    x_ptrs = x + (j * seq_len + i) * seq_len + offs_k
    vals = tl.load(x_ptrs, mask=mask_k)
    # mask where i >= k (upper triangle of last-two triu keeps r>=c, here r=i,c=k)
    keep = (i >= offs_k) & mask_k
    vals = tl.where(i >= offs_k, vals, 0.)
    out_ptrs = out + (i * batch_size + j) * seq_len + offs_k
    tl.store(out_ptrs, vals, mask=mask_k)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size: int):
        super().__init__()
        self.input_size = input_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, seq_len_2 = x.shape
        out = torch.empty((seq_len, batch_size, seq_len_2), device=x.device, dtype=x.dtype)
        BLOCK_N = 16
        grid = (seq_len, batch_size, triton.cdiv(seq_len_2, BLOCK_N))
        _triu_transpose_kernel[grid](x, out, batch_size, seq_len,
                                     BLOCK_M=1, BLOCK_N=BLOCK_N)
        return out
