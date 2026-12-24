import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _emb_mean_kernel(X, W, OUT,
                     seq_length, embedding_dim,
                     BS_SEQ,  # stride of x along batch (seq_length)
                     W_ROW,  # stride of weight along embedding index (embedding_dim)
                     OUT_ROW,  # stride of out along batch (embedding_dim)
                     BLOCK_D: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_d = tl.program_id(1)

    d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    d_mask = d_offs < embedding_dim

    # pointer to x row for this batch
    x_base = X + pid_b * BS_SEQ
    w_base = W

    acc = tl.zeros((BLOCK_D,), dtype=W.dtype.element_ty)

    for s in range(seq_length):
        idx = tl.load(x_base + s)  # scalar embedding index
        # load weight row idx, cols d_offs
        w_ptrs = w_base + idx * W_ROW + d_offs
        vals = tl.load(w_ptrs, mask=d_mask, other=0.0)
        acc += vals

    acc = acc / seq_length.to(acc.dtype)

    out_ptrs = OUT + pid_b * OUT_ROW + d_offs
    tl.store(out_ptrs, acc, mask=d_mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, padding_idx=None):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim, padding_idx=padding_idx)
        self._num_embeddings = num_embeddings
        self._embedding_dim = embedding_dim

    def forward(self, x):
        weight = self.embedding.weight
        x_dev = x.device
        batch_size = x.shape[0]
        seq_length = x.shape[1]
        embedding_dim = weight.shape[1]
        wdtype = weight.dtype

        # cast indices to int32 for kernel? keep as is; triton load handles
        out = torch.empty((batch_size, embedding_dim), device=x_dev, dtype=wdtype)

        BLOCK_D = 128
        # choose block dividing nicely; pad
        grid = (batch_size, triton.cdiv(embedding_dim, BLOCK_D))
        _emb_mean_kernel[grid](
            x, weight, out,
            seq_length, embedding_dim,
            x.stride(0),
            weight.stride(0),
            out.stride(0),
            BLOCK_D=BLOCK_D,
        )
        return out
