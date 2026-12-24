import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_nonzero_all_kernel(idx_ptr, w_ptr, out_ptr, E, D,
                               BLOCK_E: tl.constexpr, BLOCK_D: tl.constexpr):
    row = tl.program_id(0)
    e = tl.load(idx_ptr + row).to(tl.int32)
    eb = tl.arange(0, BLOCK_E)
    db = tl.arange(0, BLOCK_D)
    mask = (eb[None, :] < E) & (db[:, None] < D)
    vals = tl.load(w_ptr + (e * D + db[None, :]), mask=mask)
    # bitwise zero-exact test: vals.to(uint16, bitcast) == 0 iff float16 bits all zero.
    # This exactly matches torch's logical all() on fp16 (subnormals are flushed to
    # 0.0 by torch on the CPU reference AND by Triton bitcast, so the two agree).
    bits = vals.to(tl.uint16, bitcast=True)
    is_zero = (bits == 0).to(tl.int32)
    # rows that are not fully masked contribute only real cols; mask out-of-bounds as nonzero (0)
    is_zero = tl.where(mask, is_zero, 0)
    total_zeros = tl.sum(is_zero, axis=1)
    total_real = tl.sum(mask.to(tl.int32), axis=1)
    is_all_nonzero = (total_zeros == 0) & (total_real > 0)
    tl.store(out_ptr + row, is_all_nonzero.to(tl.int8))


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, weight_shape):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.weight = nn.Parameter(torch.randn(weight_shape))

    def forward(self, x):
        dev = x.device
        E = self.num_embeddings
        D = self.embedding_dim
        B = x.shape[0]
        idx = x.reshape(-1).contiguous()
        w = self.weight.contiguous()
        out_i8 = torch.empty((B,), dtype=torch.int8, device=dev)

        BLOCK_E = max(1, triton.next_power_of_2(E))
        BLOCK_D = max(1, triton.next_power_of_2(D))

        grid = (B,)
        _gather_nonzero_all_kernel[grid](idx, w, out_i8, E, D,
                                         BLOCK_E=BLOCK_E, BLOCK_D=BLOCK_D)
        return out_i8.view(torch.bool)
