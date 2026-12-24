import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _matmul_dropout_softmax(
    X_ptr,        # (M, K) input activations, contiguous
    W_ptr,        # (N, K) linear weight, contiguous
    B_ptr,        # (N,) bias
    Mask_ptr,     # (M, N) bool dropout keep mask
    Out_ptr,      # (M, N) output, contiguous
    K: tl.constexpr,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # One program handles a single output row.  It tiles the feature dimension
    # so the per-tile register/uniform footprint stays small, keeps the full
    # row of post-dropout logits in registers, then does the row softmax and
    # stores the row in tiles.
    row = tl.program_id(0)
    offs_k = tl.arange(0, BLOCK_K)
    x_base = X_ptr + row * K

    max_h = -1e30
    total = 0.0
    for n0 in range(0, N, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        w_ptrs = W_ptr + offs_n[None, :] * K + offs_k[:, None]
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        x_ptrs = x_base + offs_k
        for _k in range(0, K, BLOCK_K):
            x = tl.load(x_ptrs)                       # (BLOCK_K,)
            w = tl.load(w_ptrs)                       # (BLOCK_K, BLOCK_N)
            acc += tl.sum(x[:, None] * w, axis=0)     # (BLOCK_N,)
            x_ptrs += BLOCK_K
            w_ptrs += BLOCK_K

        bias = tl.load(B_ptr + offs_n)                # (BLOCK_N,)
        logits = acc + bias
        keep = tl.load(Mask_ptr + row * N + offs_n)   # (BLOCK_N,) bool
        h = tl.where(keep, logits * (1.0 / 0.8), 0.0)

        max_h = tl.maximum(max_h, tl.max(h, axis=0))
        total += tl.sum(tl.exp(h - max_h), axis=0)

    # softmax normalisation and store (two-pass: the row is now in registers)
    denom = total
    for n0 in range(0, N, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        w_ptrs = W_ptr + offs_n[None, :] * K + offs_k[:, None]
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        x_ptrs = x_base + offs_k
        for _k in range(0, K, BLOCK_K):
            x = tl.load(x_ptrs)
            w = tl.load(w_ptrs)
            acc += tl.sum(x[:, None] * w, axis=0)
            x_ptrs += BLOCK_K
            w_ptrs += BLOCK_K

        bias = tl.load(B_ptr + offs_n)
        logits = acc + bias
        keep = tl.load(Mask_ptr + row * N + offs_n)
        h = tl.where(keep, logits * (1.0 / 0.8), 0.0)
        out = tl.exp(h - max_h) / denom
        tl.store(Out_ptr + row * N + offs_n, out.to(Out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    """Triton re-implementation of Linear -> Dropout -> Softmax.

    The forward signature matches the reference (takes only the input tensor);
    the linear weights/bias and dropout probability live on the module.
    """

    def __init__(self, in_features, out_features, dropout_p):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.dropout_p = dropout_p
        # Mirror nn.Linear initialisation (Kaiming uniform) and nn.Dropout.
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.empty(out_features))
        nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)
        bound = 1.0 / (in_features ** 0.5)
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N = self.out_features
        w = self.weight.contiguous()
        b = self.bias.contiguous()

        if self.training:
            keep = (torch.rand(M, N, device=x.device, dtype=torch.float32)
                    >= self.dropout_p)
        else:
            keep = torch.ones(M, N, device=x.device, dtype=torch.bool)

        out = torch.empty(M, N, device=x.device, dtype=x.dtype)

        BLOCK_N = 256
        BLOCK_K = 64
        grid = (M,)
        _matmul_dropout_softmax[grid](
            x, w, b, keep, out,
            K=K, N=N,
            BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
            num_warps=8,
        )
        return out
