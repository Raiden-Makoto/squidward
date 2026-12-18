"""gfx950 k-pool top-k v2 on rows long enough for the split path.

On ROCm a row above ``split_floor_kpool`` pooled keys is selected by several
blocks over two launches (``topk_split_hist`` / ``topk_split_select``), and its
selected pools are staged before their expansion to tokens overwrites the row.
GLM-5.3-Flash's shape is covered: top-2048 over pools of 4 (512 pools a row).

The selector does not order its output and DSA attention is permutation
invariant over the selected set, so the pooled columns are compared as sets;
the tail columns are positional and compared exactly.
"""

import unittest

import torch

from sglang.srt.layers.attention.dsa.kpool_fp8_index import (
    build_kpool_topk_v2_plan,
    refresh_kpool_topk_v2_plan,
    topk_from_pooled_history_logits,
)
from sglang.srt.utils import is_gfx95_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=60, suite="base-b-test-1-gpu-small-amd-mi35x")

KPOOL, TOPK = 4, 2048
GROUP_TOPK = TOPK // KPOOL
PAGE_BASE = 1000
# split_floor_kpool: 9 to 16 rows split above 61440 pooled keys, 17 to 32 above 73728
SPLIT_FLOORS = {12: 61440, 18: 73728, 24: 73728}


def _topk(scores, token_lens, plan=None):
    """Top-k of ``scores`` rows holding ``token_lens`` tokens each, as token ids."""
    seq = torch.tensor(token_lens, dtype=torch.int32, device="cuda")
    pool = seq // KPOOL
    page_table = (
        torch.arange(scores.shape[1] * KPOOL + 64, dtype=torch.int32, device="cuda")
        .unsqueeze(0)
        .repeat(len(token_lens), 1)
        + PAGE_BASE
    )
    return topk_from_pooled_history_logits(
        logits=scores,
        group_lengths=pool,
        kpool=KPOOL,
        topk=TOPK,
        page_table=page_table,
        seq_lens=seq,
        topk_v2_plan=build_kpool_topk_v2_plan(pool) if plan is None else plan,
    )


@unittest.skipUnless(
    torch.cuda.is_available() and is_gfx95_supported(), "requires gfx950"
)
class TestDsaKpoolTopkV2SplitGfx950(CustomTestCase):
    def _assert_rows(self, out, scores, token_lens):
        self.assertEqual(out.shape, (len(token_lens), TOPK + KPOOL - 1))
        offsets = torch.arange(KPOOL, device="cuda")
        for r, tokens in enumerate(token_lens):
            pools = tokens // KPOOL
            k = min(GROUP_TOPK, pools)
            values = scores[r, :pools]
            kth = torch.topk(values, k).values[-1]
            got = out[r, : k * KPOOL].view(k, KPOOL) - PAGE_BASE
            picked = got[:, 0] // KPOOL
            # every pool expands to its own tokens, in order
            self.assertTrue(
                torch.equal(got, picked[:, None] * KPOOL + offsets), f"row {r}"
            )
            self.assertEqual(picked.unique().numel(), k, f"row {r}")
            # exactly the pools above the k-th score, filled up from its ties
            chosen = values[picked.long()]
            self.assertTrue(bool((chosen >= kth).all()), f"row {r}")
            self.assertEqual(
                int((chosen > kth).sum()), int((values > kth).sum()), f"row {r}"
            )
            # the trailing partial pool, then padding
            tail = out[r, k * KPOOL :]
            partial = tokens % KPOOL
            self.assertTrue(
                torch.equal(
                    tail[:partial] - PAGE_BASE,
                    pools * KPOOL + offsets[:partial].int(),
                ),
                f"row {r}",
            )
            self.assertTrue(bool((tail[partial:] == -1).all()), f"row {r}")

    def _scores(self, rows, pools, ties):
        scores = torch.randn(rows, pools, device="cuda")
        # a few hundred keys per value: the threshold bin holds far more ties
        # than the split path's per-row tie buffer
        return (scores * 40).round() / 40 if ties else scores

    @torch.no_grad()
    def test_long_rows_match_reference(self):
        torch.manual_seed(0)
        for rows, floor in SPLIT_FLOORS.items():
            for ties in (False, True):
                # the first pooled length above the floor, and well past it
                for pools in (floor + 1, floor + 4097, 3 * floor):
                    with self.subTest(rows=rows, pools=pools, ties=ties):
                        tokens = [pools * KPOOL + r % KPOOL for r in range(rows)]
                        scores = self._scores(rows, pools, ties)
                        self._assert_rows(_topk(scores, tokens), scores, tokens)

    @torch.no_grad()
    def test_short_and_long_rows_share_a_launch(self):
        torch.manual_seed(1)
        floor = SPLIT_FLOORS[12]
        pools = [1, 100, GROUP_TOPK, GROUP_TOPK + 1, 5000, 16385, floor - 1, floor]
        pools += [floor + 1, 2 * floor, 150_000, 150_000]
        tokens = [p * KPOOL + i % KPOOL for i, p in enumerate(pools)]
        for ties in (False, True):
            with self.subTest(ties=ties):
                scores = self._scores(len(pools), max(pools), ties)
                self._assert_rows(_topk(scores, tokens), scores, tokens)

    @torch.no_grad()
    def test_few_and_many_rows_keep_one_block_per_row(self):
        torch.manual_seed(2)
        pools = 150_000
        for rows in (1, 6, 8, 36):
            with self.subTest(rows=rows):
                tokens = [pools * KPOOL + r % KPOOL for r in range(rows)]
                scores = self._scores(rows, pools, rows == 6)
                self._assert_rows(_topk(scores, tokens), scores, tokens)

    @torch.no_grad()
    def test_graph_replay_moves_rows_across_the_floor(self):
        """A captured launch serves every length: the scratch a long row leaves
        behind must not leak into the next replay's rows."""
        torch.manual_seed(3)
        rows, width = 12, 3 * SPLIT_FLOORS[12]
        scores = torch.randn(rows, width, device="cuda")
        seq = torch.full((rows,), width * KPOOL, dtype=torch.int32, device="cuda")
        pool = seq // KPOOL
        plan = build_kpool_topk_v2_plan(pool)
        page_table = (
            torch.arange(width * KPOOL + 64, dtype=torch.int32, device="cuda")
            .unsqueeze(0)
            .repeat(rows, 1)
            + PAGE_BASE
        )

        def run():
            return topk_from_pooled_history_logits(
                logits=scores,
                group_lengths=pool,
                kpool=KPOOL,
                topk=TOPK,
                page_table=page_table,
                seq_lens=seq,
                topk_v2_plan=plan,
            )

        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = run()
        floor = SPLIT_FLOORS[12]
        cases = [
            [width * KPOOL] * rows,
            [8192 + 3] * rows,
            [(floor + 1) * KPOOL + 1] * 6 + [4096] * 6,
            [width * KPOOL - 2] * rows,
            [(floor - 1) * KPOOL] * rows,
            [300_000 + 7 * r for r in range(rows)],
        ]
        for step, tokens in enumerate(cases):
            with self.subTest(step=step):
                scores.copy_(self._scores(rows, width, step % 2 == 1))
                seq.copy_(torch.tensor(tokens, dtype=torch.int32, device="cuda"))
                pool.copy_(seq // KPOOL)
                refresh_kpool_topk_v2_plan(plan=plan, pool_lens=pool)
                graph.replay()
                self._assert_rows(out, scores, tokens)


if __name__ == "__main__":
    unittest.main()
