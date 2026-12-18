"""gfx950 k-pool indexer: the stacked x projection used by target verify."""

import unittest

import torch
import torch.nn.functional as F

from sglang.srt.layers.attention.dsa.dsa_indexer_kpool import IndexerKPool
from sglang.srt.layers.attention.dsa.kpool_fp8_index import (
    INDEX_HEAD_DIM,
    kpool_write_tail_and_maybe_compress,
)
from sglang.srt.layers.layernorm import LayerNorm
from sglang.srt.utils import is_gfx95_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=30, suite="base-b-test-1-gpu-small-amd-mi35x")

HIDDEN, N_HEADS, Q_LORA, TOKENS = 4096, 32, 1024, 6


class _Linear:
    def __init__(self, weight):
        self.weight = weight

    def __call__(self, x):
        return F.linear(x, self.weight), None


class _LoRALinear(_Linear):
    """A LoRA-wrapped linear as the indexer sees it: base weight plus a delta in forward."""

    set_lora = True

    def __init__(self, weight, delta):
        super().__init__(weight)
        self.delta = delta

    def __call__(self, x):
        return F.linear(x, self.weight + self.delta.to(self.weight.dtype)), None


def _eager(method):
    return getattr(method, "_torchdynamo_orig_callable", method)


def _bf16_weight(*shape, dtype=torch.bfloat16):
    return (torch.randn(*shape, device="cuda") * 0.02).bfloat16().to(dtype)


def _indexer() -> IndexerKPool:
    """The attributes the target-verify projections read, as a GLM-5.3-Flash NoPE indexer."""
    indexer = IndexerKPool.__new__(IndexerKPool)
    torch.nn.Module.__init__(indexer)
    indexer.layer_id = 0
    indexer.head_dim = INDEX_HEAD_DIM
    indexer.n_heads = N_HEADS
    indexer.rope_head_dim = 0
    indexer.skip_rope = True
    indexer.wq_b = _Linear(_bf16_weight(N_HEADS * INDEX_HEAD_DIM, Q_LORA))
    indexer.wk = _Linear(_bf16_weight(INDEX_HEAD_DIM, HIDDEN))
    # held in fp32, loaded from a bf16 checkpoint
    indexer.weights_proj = _Linear(_bf16_weight(N_HEADS, HIDDEN, dtype=torch.float32))
    indexer.index_kpool_compress_gate = torch.nn.Parameter(
        _bf16_weight(INDEX_HEAD_DIM, HIDDEN), requires_grad=False
    )
    indexer.k_norm = LayerNorm(INDEX_HEAD_DIM, dtype=torch.float32).cuda()
    with torch.no_grad():
        indexer.k_norm.weight.uniform_(0.5, 1.5)
        indexer.k_norm.bias.uniform_(-0.1, 0.1)
    indexer.x_proj_weight = None
    return indexer


@unittest.skipUnless(
    torch.cuda.is_available() and is_gfx95_supported(), "requires gfx950"
)
class TestKPoolFusedXProj(CustomTestCase):
    def setUp(self):
        torch.manual_seed(0)

    @torch.no_grad()
    def test_fused_matches_unfused(self):
        indexer = _indexer()
        indexer.fuse_x_projections()
        self.assertIsNotNone(indexer.x_proj_weight)
        x = torch.randn(TOKENS, HIDDEN, device="cuda").bfloat16()
        q_lora = torch.randn(TOKENS, Q_LORA, device="cuda").bfloat16()

        query, key, gate, head = indexer._get_q_k_fused_x_proj(q_lora, x)
        ref_query, ref_key, _, _ = indexer._get_q_k_bf16(
            q_lora, x, positions=None, enable_dual_stream=False, forward_batch=None
        )
        ref_gate = indexer._compute_gate_score_if_missing(x, None)
        ref_head = _eager(IndexerKPool._project_head_gates)(indexer, x)

        self.assertTrue(torch.equal(query, ref_query))
        # the fused path feeds LayerNorm the fp32 projection; the reference rounds it to bf16 first
        torch.testing.assert_close(key.float(), ref_key.float(), atol=2e-2, rtol=2e-2)
        # the k-pool tail stores the score in bf16, which is where the reference rounds it
        torch.testing.assert_close(
            gate.bfloat16().float(), ref_gate.float(), atol=1e-3, rtol=1.6e-2
        )
        torch.testing.assert_close(head, ref_head, atol=1e-5, rtol=1e-4)

    @torch.no_grad()
    def test_refresh_keeps_the_address(self):
        indexer = _indexer()
        indexer.fuse_x_projections()
        fused = indexer.x_proj_weight
        address = fused.data_ptr()
        d = INDEX_HEAD_DIM
        # a partial reload writes the parameters in place, as the weight loaders do
        indexer.wk.weight.copy_(_bf16_weight(d, HIDDEN))
        indexer.weights_proj.weight.copy_(
            _bf16_weight(N_HEADS, HIDDEN, dtype=torch.float32)
        )
        indexer.fuse_x_projections()
        self.assertIs(indexer.x_proj_weight, fused)
        self.assertEqual(indexer.x_proj_weight.data_ptr(), address)
        self.assertTrue(torch.equal(fused[:d], indexer.wk.weight))
        self.assertTrue(
            torch.equal(fused[2 * d :], indexer.weights_proj.weight.bfloat16())
        )

    @torch.no_grad()
    def test_not_fused_when_weights_proj_is_not_bf16_exact(self):
        indexer = _indexer()
        indexer.weights_proj.weight.add_(1e-6)
        indexer.fuse_x_projections()
        self.assertIsNone(indexer.x_proj_weight)

    @torch.no_grad()
    def test_reload_that_is_not_bf16_exact_is_rejected(self):
        indexer = _indexer()
        indexer.fuse_x_projections()
        stacked = indexer.x_proj_weight.clone()
        indexer.weights_proj.weight.add_(1e-6)
        with self.assertRaisesRegex(ValueError, "not bf16-exact"):
            indexer.fuse_x_projections()
        self.assertTrue(torch.equal(indexer.x_proj_weight, stacked))

    @torch.no_grad()
    def test_lora_adapter_takes_the_unfused_path(self):
        x = torch.randn(TOKENS, HIDDEN, device="cuda").bfloat16()
        q_lora = torch.randn(TOKENS, Q_LORA, device="cuda").bfloat16()
        for name in ("wk", "weights_proj"):
            with self.subTest(adapter=name):
                indexer = _indexer()
                indexer.fuse_x_projections()
                self.assertTrue(indexer._use_fused_x_proj())
                base = getattr(indexer, name).weight
                setattr(indexer, name, _LoRALinear(base, torch.randn_like(base) * 0.02))
                self.assertFalse(indexer._use_fused_x_proj())
                # the stack still holds the base weights, so it would drop the delta
                fused = indexer._get_q_k_fused_x_proj(q_lora, x)
                if name == "wk":
                    got, want = (
                        fused[1],
                        indexer._get_q_k_bf16(
                            q_lora,
                            x,
                            positions=None,
                            enable_dual_stream=False,
                            forward_batch=None,
                        )[1],
                    )
                else:
                    got, want = (
                        fused[3],
                        _eager(IndexerKPool._project_head_gates)(indexer, x),
                    )
                self.assertFalse(
                    torch.allclose(got.float(), want.float(), atol=2e-2, rtol=2e-2)
                )

    @torch.no_grad()
    def test_tail_write_accepts_a_column_slice_score(self):
        pool_size, n = 4, TOKENS
        pool = type(
            "Pool",
            (),
            dict(
                page_size=256,
                index_head_dim=INDEX_HEAD_DIM,
                index_page_size=64,
                index_kpool=pool_size,
                tail_extra_slots=n,
                quant_block_size=128,
            ),
        )()
        tail_size = pool_size + n
        key = torch.randn(n, INDEX_HEAD_DIM, device="cuda").bfloat16()
        # the score as the fused path hands it over: columns d:2d of the fp32 projection
        proj = torch.randn(n, 2 * INDEX_HEAD_DIM + N_HEADS, device="cuda")
        score_slice = proj[:, INDEX_HEAD_DIM : 2 * INDEX_HEAD_DIM]
        self.assertNotEqual(score_slice.stride(0), INDEX_HEAD_DIM)
        ape = torch.randn(pool_size, INDEX_HEAD_DIM, device="cuda")
        tail_k0 = torch.randn(1, tail_size, INDEX_HEAD_DIM, device="cuda").bfloat16()
        tail_s0 = torch.randn_like(tail_k0)
        page_nbytes = 64 * INDEX_HEAD_DIM + 64 * 4

        def run(score):
            buf = torch.zeros((2, page_nbytes), dtype=torch.uint8, device="cuda")
            tail_k, tail_s = tail_k0.clone(), tail_s0.clone()
            kpool_write_tail_and_maybe_compress(
                pool=pool,
                buf=buf,
                key=key,
                score=score,
                tail_k=tail_k,
                tail_score=tail_s,
                ape=ape,
                req_pool_indices=torch.zeros(1, dtype=torch.int64, device="cuda"),
                write_start=torch.tensor([3], dtype=torch.int32, device="cuda"),
                tail_logical_start=torch.zeros(1, dtype=torch.int32, device="cuda"),
                write_loc=torch.tensor([[0, 1]], dtype=torch.int64, device="cuda"),
                out_cache_loc=torch.arange(1, n + 1, dtype=torch.int64, device="cuda"),
                num_draft_tokens=n,
                round_scale=False,
            )
            return buf, tail_k, tail_s

        got = run(score_slice)
        want = run(score_slice.contiguous())
        for a, b in zip(got, want):
            self.assertTrue(torch.equal(a, b))
        # the tail rounds the fp32 score to bf16, as the unfused bf16 GEMM output would be
        slots = [(3 + i) % tail_size for i in range(n)]
        self.assertTrue(torch.equal(got[2][0, slots], score_slice.bfloat16()))

    @torch.no_grad()
    def test_stacked_q_projection_is_bitwise_identical(self):
        """[q_b | wq_b] as one GEMM over the q latent: GLM-5.3-Flash TP4's shapes."""
        from aiter.tuned_gemm import tgemm

        from sglang.srt.layers.quantization.unquant_hip import a16w16_stacked

        q_lora_rank, cols = 1536, N_HEADS * INDEX_HEAD_DIM
        q_b, wq_b = _bf16_weight(cols, q_lora_rank), _bf16_weight(cols, q_lora_rank)
        stacked = torch.cat([q_b, wq_b])
        # every verify size of 1 to 16 requests, and rows off the 6-row grid
        for rows in (1, 2, 6, 8, 12, 18, 24, 30, 36, 42, 48, 54, 60, 72, 84, 96):
            with self.subTest(rows=rows):
                q_lora = torch.randn(rows, q_lora_rank, device="cuda").bfloat16()
                out = a16w16_stacked(q_lora, stacked, cols)
                self.assertIsNotNone(out)
                self.assertEqual(out.shape, (rows, 2 * cols))
                want_q = tgemm.mm(q_lora, q_b, otype=torch.bfloat16)
                want_idx = tgemm.mm(q_lora, wq_b, otype=torch.bfloat16)
                self.assertTrue(torch.equal(out[:, :cols], want_q))
                self.assertTrue(torch.equal(out[:, cols:], want_idx))

    @torch.no_grad()
    def test_stacked_q_projection_falls_back(self):
        from sglang.srt.layers.quantization.unquant_hip import a16w16_stacked

        q_lora_rank, cols = 1536, N_HEADS * INDEX_HEAD_DIM
        stacked = _bf16_weight(2 * cols, q_lora_rank)
        q_lora = torch.randn(TOKENS, q_lora_rank, device="cuda").bfloat16()
        self.assertIsNotNone(a16w16_stacked(q_lora, stacked, cols))
        # a part the table has no kernel for, a ragged stack, another dtype
        self.assertIsNone(a16w16_stacked(q_lora, stacked[: 2 * 1000], 1000))
        self.assertIsNone(a16w16_stacked(q_lora, stacked[: 2 * cols - 1], cols))
        self.assertIsNone(a16w16_stacked(q_lora.float(), stacked, cols))
        self.assertIsNone(a16w16_stacked(q_lora[:0], stacked, cols))

    @torch.no_grad()
    def test_attention_stacks_only_for_target_verify(self):
        from types import SimpleNamespace

        from sglang.srt.model_executor.forward_mode import ForwardMode
        from sglang.srt.models.deepseek_common.attention_forward_methods import (
            forward_mla_rocm,
        )

        q_lora_rank, cols = 1536, N_HEADS * INDEX_HEAD_DIM
        q_b, wq_b = _bf16_weight(cols, q_lora_rank), _bf16_weight(cols, q_lora_rank)
        indexer = SimpleNamespace(wq_b=_Linear(wq_b), _use_fused_x_proj=lambda: True)
        attn = SimpleNamespace(
            q_b_wq_b_weight=torch.cat([q_b, wq_b]),
            q_b_proj=_Linear(q_b),
            indexer=indexer,
            should_run_indexer=lambda prev: prev is None,
        )
        verify = SimpleNamespace(forward_mode=ForwardMode.TARGET_VERIFY)
        q_lora = torch.randn(48, q_lora_rank, device="cuda").bfloat16()
        stack = forward_mla_rocm._stacked_q_b_wq_b

        out = stack(attn, q_lora, verify, None)
        self.assertEqual(out.shape, (48, 2 * cols))

        for mode in (
            ForwardMode.DECODE,
            ForwardMode.EXTEND,
            ForwardMode.DRAFT_EXTEND_V2,
        ):
            batch = SimpleNamespace(forward_mode=mode)
            self.assertIsNone(stack(attn, q_lora, batch, None))
        # past the measured rows, the indexer skipped, the indexer off its stacked
        # x projection, a LoRA adapter on either weight, no stack at all
        wide = torch.randn(102, q_lora_rank, device="cuda").bfloat16()
        self.assertIsNone(stack(attn, wide, verify, None))
        self.assertIsNone(stack(attn, q_lora, verify, torch.zeros(1)))
        indexer._use_fused_x_proj = lambda: False
        self.assertIsNone(stack(attn, q_lora, verify, None))
        indexer._use_fused_x_proj = lambda: True
        attn.q_b_proj = _LoRALinear(q_b, torch.zeros_like(q_b))
        self.assertIsNone(stack(attn, q_lora, verify, None))
        attn.q_b_proj = _Linear(q_b)
        indexer.wq_b = _LoRALinear(wq_b, torch.zeros_like(wq_b))
        self.assertIsNone(stack(attn, q_lora, verify, None))
        indexer.wq_b = _Linear(wq_b)
        del attn.q_b_wq_b_weight
        self.assertIsNone(stack(attn, q_lora, verify, None))

    @torch.no_grad()
    def test_indexer_takes_the_stacked_query_once(self):
        indexer = _indexer()
        indexer.fuse_x_projections()
        x = torch.randn(TOKENS, HIDDEN, device="cuda").bfloat16()
        q_lora = torch.randn(TOKENS, Q_LORA, device="cuda").bfloat16()
        want = indexer._get_q_k_fused_x_proj(q_lora, x, norm_and_rotate=False)

        cols = N_HEADS * INDEX_HEAD_DIM
        wide = torch.randn(TOKENS, 2 * cols, device="cuda", dtype=torch.bfloat16)
        wide[:, cols:] = indexer.wq_b(q_lora)[0]
        indexer.__dict__["_stacked_wq_b_out"] = wide[:, cols:]
        got = indexer._get_q_k_fused_x_proj(q_lora, x, norm_and_rotate=False)
        self.assertNotIn("_stacked_wq_b_out", indexer.__dict__)
        for a, b in zip(got, want):
            self.assertTrue(torch.equal(a, b))
        self.assertEqual(got[0].shape, (TOKENS, N_HEADS, INDEX_HEAD_DIM))

    @torch.no_grad()
    def test_tail_write_with_key_norm_and_query_quant(self):
        from sglang.kernels.ops.attention.fla.layernorm_gated import _layer_norm_fwd
        from sglang.kernels.ops.quantization.act_quant_tilelang import act_quant
        from sglang.srt.layers.attention.dsa.dsa_indexer import rotate_activation

        pool_size, n, d = 4, TOKENS, INDEX_HEAD_DIM
        pool = type(
            "Pool",
            (),
            dict(
                page_size=256,
                index_head_dim=d,
                index_page_size=64,
                index_kpool=pool_size,
                tail_extra_slots=n,
                quant_block_size=128,
            ),
        )()
        tail_size = pool_size + n
        k_norm = LayerNorm(d, dtype=torch.float32).cuda()
        k_norm.weight.uniform_(0.5, 1.5)
        k_norm.bias.uniform_(-0.1, 0.1)
        key_norm = (k_norm.weight, k_norm.bias, k_norm.variance_epsilon)
        head_scale, softmax_scale = N_HEADS**-0.5, d**-0.5
        page_nbytes = 64 * d + 64 * 4

        for bs, pad, round_scale in ((3, 2, True), (16, 0, False), (1, 7, True)):
            with self.subTest(bs=bs, pad=pad, round_scale=round_scale):
                rows = bs * n + pad
                # one fp32 projection: key | score | head gates; pad rows are MoE padding
                proj = torch.randn(rows, 2 * d + N_HEADS, device="cuda")
                query = torch.randn(rows, N_HEADS, d, device="cuda").bfloat16()
                ape = torch.randn(pool_size, d, device="cuda")
                tail_k0 = torch.randn(bs, tail_size, d, device="cuda").bfloat16()
                tail_s0 = torch.randn_like(tail_k0)

                def run(key, **fused):
                    buf = torch.zeros(
                        (2 * bs, page_nbytes), dtype=torch.uint8, device="cuda"
                    )
                    tail_k, tail_s = tail_k0.clone(), tail_s0.clone()
                    q_out = kpool_write_tail_and_maybe_compress(
                        pool=pool,
                        buf=buf,
                        key=key[: bs * n],
                        score=proj[: bs * n, d : 2 * d],
                        tail_k=tail_k,
                        tail_score=tail_s,
                        ape=ape,
                        req_pool_indices=torch.arange(
                            bs, dtype=torch.int64, device="cuda"
                        ),
                        write_start=torch.full(
                            (bs,), 3, dtype=torch.int32, device="cuda"
                        ),
                        tail_logical_start=torch.zeros(
                            bs, dtype=torch.int32, device="cuda"
                        ),
                        write_loc=torch.arange(
                            2 * bs, dtype=torch.int64, device="cuda"
                        ).view(bs, 2),
                        out_cache_loc=torch.arange(
                            1, bs * n + 1, dtype=torch.int64, device="cuda"
                        ),
                        num_draft_tokens=n,
                        round_scale=round_scale,
                        **fused,
                    )
                    return (buf, tail_k, tail_s), q_out

                key = torch.empty(rows, d, dtype=torch.bfloat16, device="cuda")
                _layer_norm_fwd(proj[:, :d], *key_norm, out=key)
                want, _ = run(key)
                want_q, want_s = act_quant(
                    rotate_activation(query), d, "ue8m0" if round_scale else None
                )
                want_w = (
                    (proj[:, 2 * d :] * head_scale).unsqueeze(-1)
                    * want_s
                    * softmax_scale
                )

                got, (q_fp8, q_scale, weights) = run(
                    proj[:, :d],
                    key_norm=key_norm,
                    query=query,
                    head_weights=proj[:, 2 * d :],
                    head_scale=head_scale,
                    softmax_scale=softmax_scale,
                )
                # the LayerNorm matches `_layer_norm_fwd` up to reduction order
                k_diff = (got[1].float() - want[1].float()).abs().max().item()
                self.assertLessEqual(k_diff, 2e-2)
                self.assertTrue(torch.equal(got[2], want[2]))
                self.assertGreater((got[0] == want[0]).float().mean().item(), 0.99)
                self.assertTrue(
                    torch.equal(q_fp8.view(torch.uint8), want_q.view(torch.uint8))
                )
                self.assertTrue(torch.equal(q_scale, want_s))
                self.assertTrue(torch.equal(weights, want_w))

                # the query as the right-hand columns of a wider GEMM output
                wide = torch.randn(
                    rows, 2 * N_HEADS * d, device="cuda", dtype=torch.bfloat16
                )
                wide[:, N_HEADS * d :] = query.flatten(1)
                sliced = wide[:, N_HEADS * d :].unflatten(-1, (N_HEADS, d))
                self.assertFalse(sliced.is_contiguous())
                got_s, q_out_s = run(
                    proj[:, :d],
                    key_norm=key_norm,
                    query=sliced,
                    head_weights=proj[:, 2 * d :],
                    head_scale=head_scale,
                    softmax_scale=softmax_scale,
                )
                for a, b in zip(got_s + q_out_s, got + (q_fp8, q_scale, weights)):
                    self.assertTrue(
                        torch.equal(a.view(torch.uint8), b.view(torch.uint8))
                    )


if __name__ == "__main__":
    unittest.main()
