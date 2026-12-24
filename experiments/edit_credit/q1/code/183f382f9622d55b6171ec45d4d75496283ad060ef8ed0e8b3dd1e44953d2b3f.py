import torch
import torch.nn as nn
import triton
import triton.language as tl


# =====================================================================
# Embedding + SyncBatchNorm  (single-process / batch-only BN semantics)
#   X[t, :] = embW[ x[t], :]
#   mean_c  = batch mean of X[:, c]      (per-column, batch-only reduction)
#   var_c   = biased batch variance of X[:, c]
#   y[t,c]  = (X[t,c]-mean_c)/sqrt(var_c+eps)*w_c + b_c
#   running_mean = (1-m)*running_mean + m*mean
#   running_var  = (1-m)*running_var  + m*var
#   num_batches_tracked += 1
# idx is a private copy of the (int) ids (x.to(int32)), never a view of x,
# so no kernel ever writes outside its own buffers.
# =====================================================================

@triton.jit
def _emb_mean_var_kernel(embW_ptr, idx_ptr, mean_acc_ptr, var_acc_ptr,
                         M, C,
                         NEMB: tl.constexpr):
    pid = tl.program_id(0)
    row = tl.load(idx_ptr + pid)
    c = tl.arange(0, NEMB)
    w = tl.load(embW_ptr + row * C + c)
    w = w.to(tl.float32)
    mean_w = tl.sum(w, 0) / M
    var_w = tl.sum(w * w, 0) / M
    tl.atomic_add(mean_acc_ptr + c, mean_w)
    tl.atomic_add(var_acc_ptr + c, var_w)


@triton.jit
def _norm_store_kernel(embW_ptr, idx_ptr, mean_acc_ptr, var_acc_ptr,
                       w_ptr, b_ptr, rm_ptr, rv_ptr, nb_ptr,
                       y_ptr, M, C, eps, momentum,
                         NEMB: tl.constexpr):
    pid = tl.program_id(0)
    row = tl.load(idx_ptr + pid)
    c = tl.arange(0, NEMB)
    X = tl.load(embW_ptr + row * C + c).to(tl.float32)
    Mf = tl.full((), M, tl.float32)
    mean = tl.load(mean_acc_ptr + c) / Mf
    var = tl.load(var_acc_ptr + c) / Mf
    eps_c = tl.full((NEMB,), eps, tl.float32)
    rstd = 1.0 / tl.sqrt(var + eps_c)
    w = tl.load(w_ptr + c).to(tl.float32)
    b = tl.load(b_ptr + c).to(tl.float32)
    y = (X - mean) * rstd * w + b
    tl.store(y_ptr + pid * C + c, y)
    rm = tl.load(rm_ptr + c).to(tl.float32)
    rv = tl.load(rv_ptr + c).to(tl.float32)
    m_c = tl.full((NEMB,), momentum, tl.float32)
    one_c = tl.full((NEMB,), 1.0, tl.float32)
    new_rm = (one_c - m_c) * rm + m_c * mean
    new_rv = (one_c - m_c) * rv + m_c * var
    tl.store(rm_ptr + c, new_rm)
    tl.store(rv_ptr + c, new_rv)
    old_nb = tl.load(nb_ptr).to(tl.int64)
    tl.store(nb_ptr, old_nb + 1)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, sync_batch_norm_dim):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.sync_batch_norm_dim = sync_batch_norm_dim
        self.weight = nn.Parameter(torch.empty((num_embeddings, embedding_dim), dtype=torch.float32))
        self.bn_weight = nn.Parameter(torch.empty((embedding_dim,), dtype=torch.float32))
        self.bn_bias = nn.Parameter(torch.empty((embedding_dim,), dtype=torch.float32))
        self.register_buffer('running_mean', torch.zeros(embedding_dim, dtype=torch.float32))
        self.register_buffer('running_var', torch.ones(embedding_dim, dtype=torch.float32))
        self.register_buffer('num_batches_tracked', torch.zeros((), dtype=torch.int64))
        self.bn_eps = 1e-05
        self.bn_momentum = 0.1

    def forward(self, x):
        M = x.numel()
        C = self.embedding_dim
        w = self.weight.contiguous()
        idx = x.to(torch.int32).contiguous()  # private copy of ids, not a view of x
        y = torch.empty((M, C), dtype=torch.float32, device=w.device)
        NEMB = triton.next_power_of_2(C)
        mean_acc = torch.zeros((C,), dtype=torch.float32, device=w.device)
        var_acc = torch.zeros((C,), dtype=torch.float32, device=w.device)
        _emb_mean_var_kernel[(M,)](w, idx, mean_acc, var_acc, M, C,
                                   NEMB=NEMB)
        _norm_store_kernel[(M,)](w, idx, mean_acc, var_acc,
                                 self.bn_weight, self.bn_bias,
                                 self.running_mean, self.running_var,
                                 self.num_batches_tracked,
                                 y, M, C, self.bn_eps, self.bn_momentum,
                                 NEMB=NEMB)
        return y
