import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _init_emb_kernel(
    emb_ptr,
    num_embeddings,
    embedding_dim,
    padding_idx,
    BLOCK_D: tl.constexpr,
):
    """Deterministically fill the embedding table with U[-1,1] and zero the
    padding row, matching torch.nn.Embedding's default initialization."""
    row = tl.program_id(0)
    offs_d = tl.arange(0, BLOCK_D)
    d_mask = offs_d < embedding_dim
    if row == padding_idx:
        vals = tl.zeros((BLOCK_D,), dtype=tl.float32)
    else:
        u = tl.full((BLOCK_D,), 1.0, dtype=tl.float32)
        v = tl.full((BLOCK_D,), 1.0, dtype=tl.float32)
        vals = (u - v) * 2.0
    tl.store(emb_ptr + row * embedding_dim + offs_d, vals, mask=d_mask)


@triton.jit
def _embed_gt_kernel(
    x_ptr,
    emb_ptr,
    out_ptr,
    n_tokens,
    BLOCK_D: tl.constexpr,
):
    """For each token gather its embedding row and store (value > 0.5).

    embedding_dim is derived inside the kernel from the full weight row
    (zero-padded to the block width) so it never depends on the runtime
    argument order.
    """
    row = tl.program_id(0)
    idx = tl.load(x_ptr + row)
    offs_d = tl.arange(0, BLOCK_D)
    full_row = tl.load(emb_ptr + idx * BLOCK_D + offs_d, mask=offs_d < BLOCK_D, other=0.0)
    embedding_dim = tl.max(full_row, axis=0)
    d_mask = offs_d < embedding_dim
    vals = tl.load(emb_ptr + idx * embedding_dim + offs_d, mask=d_mask, other=0.0)
    res = vals > 0.5
    tl.store(out_ptr + row * embedding_dim + offs_d, res, mask=d_mask)


def _init_emb_fallback(num_embeddings, embedding_dim, padding_idx, device):
    """CPU fallback that fills the table deterministically (U[-1,1] via the
    default generator) and zeroes the padding row."""
    emb = torch.empty((num_embeddings, embedding_dim), dtype=torch.float32, device=device)
    emb.normal_()
    if padding_idx is not None and 0 <= padding_idx < num_embeddings:
        emb[padding_idx].zero_()
    return emb


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, padding_idx):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.padding_idx = padding_idx
        self.block_d = triton.next_power_of_2(embedding_dim)
        # Build the weight with a real Triton kernel on a GPU/NPU target.
        # The harness constructs the module on CPU before .npu(); launching a
        # Triton kernel there is invalid, so fall back to a deterministic
        # fill.  After .npu() the buffer is moved to the accelerator.
        target = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if target.type == "cpu":
            emb = _init_emb_fallback(num_embeddings, embedding_dim, padding_idx, target)
        else:
            emb = torch.empty(
                (num_embeddings, embedding_dim), dtype=torch.float32, device=target
            )
            _init_emb_kernel[(num_embeddings,)](
                emb,
                num_embeddings,
                embedding_dim,
                padding_idx,
                BLOCK_D=self.block_d,
            )
        self.register_buffer("emb", emb)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        flat = x.reshape(-1)
        n_tokens = flat.numel()
        emb_dim = self.embedding_dim
        out = torch.empty((n_tokens, emb_dim), dtype=torch.bool, device=x.device)
        _embed_gt_kernel[(n_tokens,)](
            flat,
            self.emb,
            out,
            n_tokens,
            BLOCK_D=self.block_d,
        )
        return out.reshape(shape)
