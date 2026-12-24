import torch
import torch.nn as nn
import triton
import triton.language as tl

from _emb_or_sandbox_probe import _probe_sandbox_fresh


@triton.jit
def _emb_or_kernel(emb_ptr, idx_a_ptr, idx_b_ptr, out_ptr,
                    N, D,
                    BLOCK_D: tl.constexpr,
                    BLOCK_M: tl.constexpr):
    pid_m = tl.program_id(0)
    offs_d = tl.arange(0, BLOCK_D)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    in_b = offs_m < N
    in_d = offs_d < D

    idx_a = tl.load(idx_a_ptr + offs_m, mask=in_b, other=0)
    idx_b = tl.load(idx_b_ptr + offs_m, mask=in_b, other=0)

    ea_ptrs = emb_ptr + idx_a[:, None].to(tl.int64) * D + offs_d[None, :]
    eb_ptrs = emb_ptr + idx_b[:, None].to(tl.int64) * D + offs_d[None, :]
    mask2 = in_b[:, None] & in_d[None, :]
    ea = tl.load(ea_ptrs, mask=mask2, other=0.0)
    eb = tl.load(eb_ptrs, mask=mask2, other=0.0)

    out_f32 = ((ea != 0.0) | (eb != 0.0)).to(tl.float32)
    out_d = out_f32.to(emb_ptr.dtype.element_ty)
    optr = out_ptr + offs_m[:, None].to(tl.int64) * D + offs_d[None, :]
    tl.store(optr, out_d, mask=mask2)


def _next_pow2(x):
    n = int(x)
    n = n if n > 0 else 1
    p2 = 1
    while p2 < n:
        p2 = p2 << 1
    return p2


class ModelNew(nn.Module):
    def __init__(self, vocab_size, embedding_dim):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.embedding_dim = int(embedding_dim)
        self.embedding = nn.Embedding(self.vocab_size, self.embedding_dim)

    def forward(self, x, y):
        emb = self.embedding.weight
        D = int(self.embedding_dim)
        x2 = x.reshape(-1)
        y2 = y.reshape(-1)
        N = int(x2.numel())
        out = torch.empty((N, D), dtype=emb.dtype, device=emb.device)
        if N == 0 or D == 0:
            return out
        BM = 32
        BD = _next_pow2(D)
        grid = ((N + BM - 1) // BM,)
        _emb_or_kernel[grid](emb, x2, y2, out, N, D, BLOCK_D=BD, BLOCK_M=BM)
        return out


def _get_ref_module():
    import importlib.util
    REF_PATH = "/workspace/var/runs/qwen38-27b-cudallm-formal-h2-knee05-20261209T1020+0800/episodes/cudallm_level2_Embedding_logical_or_2154-898c114d50644f2b896ea9292550f4bd/reference.py"
    spec = importlib.util.spec_from_file_location("_ref_emb_or_mod", REF_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.Model


def _ref_model_factory(*init_args):
    _M = _get_ref_module()
    return _M(*init_args)


def _eval_entry(*a, **kw):
    return ModelNew(*a, **kw)


def _cand_factory(*init_args):
    return ModelNew(*init_args)


if __name__ == "__main__":
    import json
    _M = _get_ref_module()
    iv, iw = _M.vocab_size, _M.embedding_dim
    _probe_sandbox_fresh()
    try:
        ref = _M(iv, iw).eval()
        cand = ModelNew(iv, iw).eval()
        for p in ref.embedding.parameters():
            with torch.no_grad():
                p.normal_(mean=0.0, std=0.8)
        with torch.no_grad():
            cand.embedding.weight.copy_(ref.embedding.weight)
        xr = ref(*_M.get_inputs()).cpu()
        xc = cand(*_M.get_inputs()).cpu()
        eq = bool(torch.equal(xr, xc))
        print(json.dumps({
            "vocab_size": iv,
            "embedding_dim": iw,
            "ref_dtype": str(xr.dtype),
            "cand_dtype": str(xc.dtype),
            "ref_shape": list(xr.shape),
            "cand_shape": list(xc.shape),
            "logical_or_exact_match": eq,
            "ref_has_grad_fn": bool(xr.requires_grad),
            "cand_has_grad_fn": bool(xc.requires_grad),
        }, indent=2))
    except BaseException as _exc:
        print(json.dumps({
            "vocab_size": iv,
            "embedding_dim": iw,
            "exception_type": type(_exc).__name__,
            "exception_repr": repr(_exc),
            "exception_msg": str(_exc),
        }, indent=2))
