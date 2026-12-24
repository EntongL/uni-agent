import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_mse_kernel(weight_ptr, x_ptr, target_ptr, out_ptr,
                           embedding_dim, batch_size,
                           BLOCK_DIM: tl.constexpr, BLOCK_BATCH: tl.constexpr):
    # Each program handles one batch element (one embedding lookup row)
    pid = tl.program_id(0)
    if pid >= batch_size:
        return
    idx = tl.load(x_ptr + pid)
    dim_offsets = tl.arange(0, BLOCK_DIM)
    mask = dim_offsets < embedding_dim
    # gather embedding row
    emb = tl.load(weight_ptr + idx * embedding_dim + dim_offsets, mask=mask, other=0.0)
    tgt = tl.load(target_ptr + pid * embedding_dim + dim_offsets, mask=mask, other=0.0)
    diff = emb - tgt
    mse = tl.sum(diff * diff) / embedding_dim
    tl.store(out_ptr + pid, mse)


@triton.jit
def _reduce_sum_kernel(partial_ptr, final_ptr, batch_size, BLOCK: tl.constexpr):
    total = tl.zeros((), dtype=tl.float32)
    for off in range(0, batch_size, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < batch_size
        total += tl.sum(tl.load(partial_ptr + idx, mask=mask, other=0.0))
    tl.store(final_ptr, total / batch_size)


class ModelNew(nn.Module):
    def __init__(self, embedding_dim, num_embeddings, weight_initializer):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_embeddings = num_embeddings
        self.register_buffer("weight", torch.empty(num_embeddings, embedding_dim, dtype=torch.float32))
        if weight_initializer == "uniform":
            torch.nn.init.uniform_(self.weight)
        elif weight_initializer == "normal":
            torch.nn.init.normal_(self.weight)

    def forward(self, x, target):
        batch_size = x.shape[0]
        embedding_dim = self.embedding_dim
        device = target.device
        partial = torch.empty(batch_size, device=device, dtype=torch.float32)
        final = torch.empty(1, device=device, dtype=torch.float32)

        BLOCK_DIM = 16
        while BLOCK_DIM < embedding_dim:
            BLOCK_DIM *= 2

        _embedding_mse_kernel[(batch_size,)](
            self.weight, x, target, partial,
            embedding_dim, batch_size,
            BLOCK_DIM=BLOCK_DIM, BLOCK_BATCH=1,
            num_warps=1,
        )
        BLOCK = 256
        _reduce_sum_kernel[(1,)](
            partial, final, batch_size,
            BLOCK=BLOCK,
            num_warps=1,
        )
        return final[0]
