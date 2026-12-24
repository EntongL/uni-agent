import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_gt_kernel(weight_ptr, index_ptr, out_ptr,
                         seq_len, embedding_dim,
                         BLOCK_POS: tl.constexpr, BLOCK_DIM: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_t = tl.program_id(1)

    pos = tl.arange(0, BLOCK_POS)
    pos_mask = pos < seq_len
    dim = pid_t * BLOCK_DIM + tl.arange(0, BLOCK_DIM)
    dim_mask = dim < embedding_dim

    idx = tl.load(index_ptr + pid_b * seq_len + pos, mask=pos_mask, other=0)
    w = tl.load(weight_ptr + idx[:, None] * embedding_dim + dim[None, :],
                mask=pos_mask[:, None] & dim_mask[None, :], other=0.0)

    res = (w > 0.5).to(tl.uint8)
    tl.store(out_ptr + (pid_b * seq_len + pos)[:, None] * embedding_dim + dim[None, :],
             res, mask=pos_mask[:, None] & dim_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, padding_idx):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.padding_idx = padding_idx
        self.register_buffer(
            "weight",
            torch.nn.init.normal_(torch.empty((num_embeddings, embedding_dim), dtype=torch.float32)),
        )
        # Honor nn.Embedding's padding_idx: the padding row is zero so the
        # lookup returns 0 for the padding index (matching the reference).
        if padding_idx is not None:
            self.weight[padding_idx] = 0.0
        self._dev_weight = None
        self._dev_weight_key = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        device = x.device
        key = (device, x.dtype)
        if self._dev_weight is None or self._dev_weight_key != key:
            self._dev_weight = self.weight.to(device)
            self._dev_weight_key = key
        weight = self._dev_weight

        embedding_dim = self.embedding_dim
        batch, seq_len = x.shape
        out = torch.empty((batch, seq_len, embedding_dim), dtype=torch.bool, device=device)
        BLOCK_POS = 128
        BLOCK_DIM = 512
        grid = (batch, triton.cdiv(embedding_dim, BLOCK_DIM))
        _embedding_gt_kernel[grid](
            weight, x, out,
            seq_len, embedding_dim,
            BLOCK_POS=BLOCK_POS, BLOCK_DIM=BLOCK_DIM,
        )
        return out
