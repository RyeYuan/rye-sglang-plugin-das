from __future__ import annotations

import os
import unittest
from unittest.mock import patch


@unittest.skipUnless(
    os.environ.get("HCU_PLUGIN_RUN_LAYER_FIX_TESTS") == "1",
    "requires pinned container runtime",
)
class W4A8FixedDecodeSelectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        global M, envs
        from hcu_sglang.environ import register_envs

        register_envs()
        from sglang.srt.environ import envs
        from hcu_sglang.layers.moe import mega_moe as M

    def shape(self, **changes):
        base = {
            "num_experts": 384,
            "num_topk": 6,
            "hidden": 5120,
            "intermediate_hidden": 2304,
            "num_ranks": 8,
        }
        base.update(changes)
        return base

    def call(self, cu_count=72, device_index=0, **changes):
        from hcu_sglang.utils import detection

        with patch.object(M, "_is_hcu", True), patch.object(
            detection, "get_gcn_arch", return_value="gfx938:sramecc+:xnack-"
        ), patch.object(
            M.torch.cuda, "current_device", return_value=device_index
        ), patch.object(
            M.torch.cuda, "get_device_properties"
        ) as props:
            props.return_value.multi_processor_count = cu_count
            out = M._w4a8_fixed_decode_capacity(**self.shape(**changes))
            if props.called:
                props.assert_called_with(device_index)
            return out

    def test_default_is_disabled(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SGLANG_HCU_W4A8_MEGA_MOE_FIXED_DECODE", None)
            self.assertIsNone(self.call(num_ranks=32, num_experts=416, cu_count=64))
            self.assertIsNone(self.call(num_ranks=32, num_experts=448, cu_count=72))

    def test_enabled_and_original_use_the_same_capacity(self):
        with patch.dict(
            os.environ, {"SGLANG_HCU_W4A8_MEGA_MOE_FIXED_DECODE": "1"}, clear=False
        ):
            for variant in (None, "opt", "original"):
                if variant is None:
                    os.environ.pop("DG_W4A8_MLS_DECODE_IMPL", None)
                else:
                    os.environ["DG_W4A8_MLS_DECODE_IMPL"] = variant
                for cu_count in (64, 72):
                    for ep, experts in ((8, 384), (16, 384), (32, 384), (32, 416), (32, 448)):
                        self.assertEqual(
                            self.call(num_ranks=ep, num_experts=experts, cu_count=cu_count, device_index=3),
                            192,
                        )
                self.assertIsNone(self.call(num_ranks=16, num_experts=448))
                self.assertIsNone(self.call(num_ranks=16, num_experts=416))

    def test_batch_mode(self):
        from types import SimpleNamespace
        from sglang.srt.model_executor.forward_batch_info import ForwardMode

        with patch.object(M, "get_is_capture_mode", return_value=False):
            batch = SimpleNamespace(is_extend_in_batch=False, global_forward_mode=None,
                                    forward_mode=ForwardMode.TARGET_VERIFY)
            self.assertTrue(M._w4a8_decode_batch(batch))
            batch.forward_mode = ForwardMode.IDLE
            self.assertTrue(M._w4a8_decode_batch(batch))
            batch.global_forward_mode = ForwardMode.EXTEND
            self.assertFalse(M._w4a8_decode_batch(batch))
            batch.global_forward_mode = ForwardMode.DECODE
            self.assertTrue(M._w4a8_decode_batch(batch))
            batch.is_extend_in_batch = True
            self.assertFalse(M._w4a8_decode_batch(batch))
            self.assertFalse(M._w4a8_decode_batch(None))
        with patch.object(M, "get_is_capture_mode", return_value=True):
            extend_batch = SimpleNamespace(is_extend_in_batch=False, global_forward_mode=ForwardMode.EXTEND,
                                           forward_mode=ForwardMode.EXTEND)
            self.assertFalse(M._w4a8_decode_batch(extend_batch))
            decode_batch = SimpleNamespace(is_extend_in_batch=False, global_forward_mode=ForwardMode.DECODE,
                                           forward_mode=ForwardMode.DECODE)
            self.assertTrue(M._w4a8_decode_batch(decode_batch))
            self.assertTrue(M._w4a8_decode_batch(None))

    def test_unsupported_ep_and_shape_fall_through(self):
        with patch.dict(
            os.environ, {"SGLANG_HCU_W4A8_MEGA_MOE_FIXED_DECODE": "1"}, clear=False
        ):
            self.assertIsNone(self.call(num_ranks=4))
            self.assertIsNone(self.call(hidden=6144))
            self.assertIsNone(self.call(intermediate_hidden=2048))
            self.assertIsNone(self.call(num_topk=8))
            self.assertIsNone(self.call(num_experts=256))

    def test_non_gfx938_and_cu_count_fall_through(self):
        from hcu_sglang.utils import detection

        with patch.dict(
            os.environ, {"SGLANG_HCU_W4A8_MEGA_MOE_FIXED_DECODE": "1"}, clear=False
        ):
            with patch.object(M, "_is_hcu", True), patch.object(
                detection, "get_gcn_arch", return_value="gfx936"
            ), patch.object(M.torch.cuda, "get_device_properties") as props:
                props.return_value.multi_processor_count = 72
                self.assertIsNone(M._w4a8_fixed_decode_capacity(**self.shape()))
            with patch.object(M, "_is_hcu", True), patch.object(
                detection, "get_gcn_arch", return_value="gfx938"
            ), patch.object(M.torch.cuda, "current_device", return_value=1), patch.object(
                M.torch.cuda, "get_device_properties"
            ) as props:
                props.return_value.multi_processor_count = 64
                self.assertEqual(M._w4a8_fixed_decode_capacity(**self.shape()), 192)
                props.assert_called_with(1)
                props.return_value.multi_processor_count = 72
                self.assertEqual(M._w4a8_fixed_decode_capacity(**self.shape()), 192)
                props.return_value.multi_processor_count = 80
                self.assertIsNone(M._w4a8_fixed_decode_capacity(**self.shape()))

    def test_explicit_disable(self):
        for name, value in (
            ("SGLANG_HCU_W4A8_MEGA_MOE_FIXED_DECODE", "0"),
            ("DG_W4A8_MLS", "0"),
            ("DG_W4A8_MLS_DECODE", "0"),
            ("DG_W4A8_MLS_DECODE", "1"),
            ("DG_W4A8_MLS_DECODE_BF16", "0"),
        ):
            with self.subTest(override=name), patch.dict(os.environ, {name: value}):
                self.assertIsNone(self.call())

    def test_unknown_variant(self):
        with patch.dict(
            os.environ,
            {
                "SGLANG_HCU_W4A8_MEGA_MOE_FIXED_DECODE": "1",
                "DG_W4A8_MLS_DECODE_IMPL": "typo",
            },
            clear=False,
        ):
            with self.assertRaisesRegex(ValueError, "DG_W4A8_MLS_DECODE_IMPL"):
                self.call()

    def test_idle_mls_rank_prepares_before_launch(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        import deepgemm.mega
        import torch

        experts = SimpleNamespace(mega_l1_weights=None, mega_l2_weights=None)
        buf = SimpleNamespace(_w4a8_mls=object(), num_topk=6)
        ops = Mock()
        with patch.object(deepgemm.mega, "mega_moe_preprocess", ops.prepare), patch.object(
            deepgemm.mega, "fp8_mega_moe", ops.launch
        ):
            y = M._run_deep_gemm_hcu_w4a8_mega_moe(
                torch.empty(0, 5120), None, None, experts, buf, dispatch_num_tokens=17
            )
        self.assertEqual([c[0] for c in ops.mock_calls], ["prepare", "launch"])
        x, ids, weights, target, count = ops.prepare.call_args.args
        self.assertEqual((x.shape, x.dtype), ((0, 5120), torch.bfloat16))
        self.assertEqual((ids.shape, ids.dtype), ((0, 6), torch.int32))
        self.assertEqual((weights.shape, weights.dtype), ((0, 6), torch.float32))
        self.assertIs(target, buf)
        self.assertEqual(count, 0)
        self.assertEqual(y.shape, (0, 5120))

    def test_compatible_overrides_are_accepted(self):
        with patch.dict(
            os.environ,
            {
                "SGLANG_HCU_W4A8_MEGA_MOE_FIXED_DECODE": "1",
                "DG_W4A8_MLS_DECODE_IMPL": "opt",
                "DG_W4A8_MLS_DECODE": "4",
                "DG_W4A8_MLS_DECODE_BF16": "1",
            },
            clear=False,
        ):
            self.assertEqual(self.call(), 192)


if __name__ == "__main__":
    unittest.main()
