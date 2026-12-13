"""Comprehensive CPU unit tests for competition.temporal_s1."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from competition.temporal_s1.dataset_builder import (
    build_balanced_examples_from_records,
    compose_multi_occurrence_sequence,
    extract_finevideo_activities,
    extract_uniform_frames,
    load_examples_jsonl,
    load_qvhighlights_records,
    manifest_sha256,
    parse_timestamp_str,
    save_examples_jsonl,
)
from competition.temporal_s1.decoder import decode_from_config, decode_intervals, fit_temperature_calibration
from competition.temporal_s1.features import (
    HiddenStateTap,
    build_timestamped_frame_messages,
    extract_multilayer_temporal_features,
    extract_temporal_features,
    find_vision_blocks,
    resolve_language_layers,
)
from competition.temporal_s1.head import (
    TemporalDecisionConfig,
    TemporalDecisionHead,
    TemporalDecisionLoss,
    build_bin_targets,
)
from competition.temporal_s1.metrics import (
    compute_brier,
    compute_ece,
    evaluate_predictions,
    match_spans,
    parse_generative_ranges,
    temporal_iou,
)
from competition.temporal_s1.schema import TemporalDecisionOutput, TemporalExample, TemporalSpan, normalize_spans


class TestTemporalDecisionHead(unittest.TestCase):
    def test_forward_backward_and_safetensors_roundtrip(self) -> None:
        torch.manual_seed(0)
        cfg = TemporalDecisionConfig(backbone_dim=128, head_dim=64, num_heads=4, num_layers=2)
        head = TemporalDecisionHead(cfg)
        loss_fn = TemporalDecisionLoss()
        opt = torch.optim.AdamW(head.parameters(), lr=1e-2)

        bsz, max_t, max_q = 3, 12, 7
        frame_states = torch.randn(bsz, max_t, 128, dtype=torch.bfloat16, requires_grad=True)
        query_states = torch.randn(bsz, max_q, 128, dtype=torch.bfloat16, requires_grad=True)
        decision_state = torch.randn(bsz, 128, dtype=torch.bfloat16, requires_grad=True)
        frame_mask = torch.tensor(
            [
                [True] * 12,
                [True] * 8 + [False] * 4,
                [True] * 10 + [False] * 2,
            ]
        )
        query_mask = torch.tensor(
            [
                [True] * 7,
                [True] * 5 + [False] * 2,
                [True] * 6 + [False] * 1,
            ]
        )
        timestamps = torch.arange(max_t, dtype=torch.float32).unsqueeze(0).repeat(bsz, 1) + 0.5
        durations = torch.tensor([12.0, 8.0, 10.0])

        gold_spans = [
            [(2.0, 4.5), (7.5, 10.0)],  # multi-occurrence
            [(1.0, 3.0)],  # single
            [],  # absent
        ]
        targets = build_bin_targets(timestamps, gold_spans, frame_mask=frame_mask)
        self.assertEqual(targets["y_present"].tolist(), [1.0, 1.0, 0.0])
        self.assertEqual(float(targets["y_active"][2].sum().item()), 0.0)

        out = head(
            frame_states,
            timestamps,
            durations,
            query_states,
            decision_state,
            frame_mask=frame_mask,
            query_mask=query_mask,
        )
        losses = loss_fn(out, targets, frame_mask=frame_mask)
        self.assertTrue(torch.isfinite(losses["loss"]).item())

        # Verify gradients flow through BOTH head AND back into bf16 backbone states!
        losses["loss"].backward()
        self.assertIsNotNone(frame_states.grad)
        self.assertGreater(float(frame_states.grad.abs().sum().item()), 0.0)
        self.assertGreater(float(query_states.grad.abs().sum().item()), 0.0)
        self.assertGreater(float(decision_state.grad.abs().sum().item()), 0.0)
        opt.step()

        # Verify safetensors save/reload bit-exact parity
        head.eval()
        with tempfile.TemporaryDirectory() as tmp:
            head.save_pretrained(tmp)
            reloaded = TemporalDecisionHead.from_pretrained(tmp).eval()
            with torch.no_grad():
                o1 = head(
                    frame_states.detach(),
                    timestamps,
                    durations,
                    query_states.detach(),
                    decision_state.detach(),
                    frame_mask=frame_mask,
                    query_mask=query_mask,
                )
                o2 = reloaded(
                    frame_states.detach(),
                    timestamps,
                    durations,
                    query_states.detach(),
                    decision_state.detach(),
                    frame_mask=frame_mask,
                    query_mask=query_mask,
                )
            for k in o1:
                self.assertLessEqual(float((o1[k] - o2[k]).abs().max().item()), 1e-6)

            dec = decode_from_config(
                reloaded.calibrated_probabilities(o2),
                timestamps[0].tolist(),
                duration=12.0,
                config=cfg,
                batch_index=0,
                valid_frames=12,
            )
            self.assertTrue(dec.raw_valid)
            self.assertGreaterEqual(dec.p_present, 0.0)
            self.assertLessEqual(dec.p_present, 1.0)


class TestDecoderAndCalibration(unittest.TestCase):
    def test_decode_absent_single_and_multi(self) -> None:
        ts = np.arange(0.5, 20.5, 1.0)
        # 1. Absent via global presence gate
        act = np.full(20, 0.8)
        out_abs = decode_intervals(0.2, act, ts, duration=20.0, present_threshold=0.5)
        self.assertEqual(out_abs.spans, [])

        # 2. Two disjoint occurrences
        act2 = np.zeros(20)
        act2[2:5] = [0.6, 0.9, 0.7]  # [2.0, 5.0]
        act2[12:16] = [0.4, 0.85, 0.8, 0.5]  # [12.0, 16.0]
        out_multi = decode_intervals(0.95, act2, ts, duration=20.0)
        self.assertEqual(len(out_multi.spans), 2)
        self.assertAlmostEqual(out_multi.spans[0].start, 2.0, places=2)
        self.assertAlmostEqual(out_multi.spans[0].end, 5.0, places=2)
        self.assertAlmostEqual(out_multi.spans[1].start, 12.0, places=2)
        self.assertAlmostEqual(out_multi.spans[1].end, 16.0, places=2)

        # 3. Adjacent occurrences split cleanly by boundary heads
        act3 = np.zeros(20)
        act3[4:10] = 0.85
        p_end = np.zeros(20)
        p_start = np.zeros(20)
        p_end[6] = 0.9
        p_start[7] = 0.9
        out_split = decode_intervals(
            0.95, act3, ts, duration=20.0, p_start=p_start, p_end=p_end, min_gap_s=0.0
        )
        # Note: contiguous [4..6] -> [4.0, 7.0] and [7..9] -> [7.0, 10.0] touch at 7.0; with min_gap_s=-0.01 keep split
        out_split_strict = decode_intervals(
            0.95, act3, ts, duration=20.0, p_start=p_start, p_end=p_end, min_gap_s=-0.01
        )
        self.assertEqual(len(out_split_strict.spans), 2)
        self.assertEqual(len(out_split.spans), 1)

    def test_temperature_calibration_reduces_nll(self) -> None:
        rng = np.random.default_rng(7)
        # Overconfident logits (scale=6x too sharp)
        true_logits = rng.normal(0.0, 1.5, size=500)
        true_probs = 1.0 / (1.0 + np.exp(-true_logits))
        y = (rng.random(500) < true_probs).astype(np.float64)
        overconfident = true_logits * 5.0

        cal = fit_temperature_calibration(overconfident, y, overconfident, y)
        self.assertGreater(cal.temperature_present, 2.5)
        self.assertLess(cal.nll_present_after, cal.nll_present_before)


class TestFeaturesAndMetrics(unittest.TestCase):
    def test_extract_temporal_features_variable_frame_counts(self) -> None:
        vs, ve, img = 248053, 248054, 248056
        # Row 0: 2 frames (2 image tokens each) + 3 query tokens
        row0 = [10, vs, img, img, ve, 11, vs, img, img, ve, 20, 21, 22]
        # Row 1: 1 frame (3 image tokens) + 2 query tokens + right padding
        row1 = [10, vs, img, img, img, ve, 30, 31, 0, 0, 0, 0, 0]
        input_ids = torch.tensor([row0, row1], dtype=torch.long)
        attn_mask = torch.tensor([[1] * 13, [1] * 8 + [0] * 5], dtype=torch.long)
        hidden = torch.arange(2 * 13 * 4, dtype=torch.float32).reshape(2, 13, 4)

        feats = extract_temporal_features(
            hidden, input_ids, attn_mask, vision_start_token_id=vs, vision_end_token_id=ve
        )
        self.assertEqual(feats.frame_counts, [2, 1])
        self.assertEqual(tuple(feats.frame_states.shape), (2, 2, 4))
        self.assertEqual(tuple(feats.query_states.shape), (2, 3, 4))
        self.assertEqual(feats.frame_mask.tolist(), [[True, True], [True, False]])
        self.assertEqual(feats.query_mask.tolist(), [[True, True, True], [True, True, False]])
        # Verify row 1 decision state equals index 7 (last real token, NOT padding index 12)
        self.assertTrue(torch.allclose(feats.decision_state[1], hidden[1, 7]))
        self.assertEqual(find_vision_blocks(row0, vs, ve), [(1, 4), (6, 9)])

    def test_metrics_matching_calibration_and_parser(self) -> None:
        examples = [
            TemporalExample("e1", "v1", "test", 30.0, "q1", [TemporalSpan(2.0, 6.0)], kind="single"),
            TemporalExample(
                "e2", "v2", "test", 30.0, "q2", [TemporalSpan(1.0, 4.0), TemporalSpan(15.0, 20.0)], kind="multi"
            ),
            TemporalExample("e3", "v3", "test", 30.0, "q3", [], kind="absent"),
            TemporalExample("e4", "v4", "test", 30.0, "q4", [], kind="absent"),
        ]
        preds = [
            TemporalDecisionOutput(0.9, [TemporalSpan(2.2, 5.8, 0.85)], latency_ms=12.0),
            TemporalDecisionOutput(
                0.95, [TemporalSpan(1.0, 4.1, 0.9), TemporalSpan(15.2, 19.8, 0.8)], latency_ms=14.0
            ),
            TemporalDecisionOutput(0.05, [], latency_ms=11.0),
            TemporalDecisionOutput(0.7, [TemporalSpan(5.0, 8.0, 0.6)], latency_ms=13.0),  # 1 absent FP
        ]
        rep = evaluate_predictions(examples, preds)
        # 3 TP, 1 FP, 0 FN at IoU 0.5
        self.assertEqual(rep["event_micro"]["iou_0.5"]["tp"], 3)
        self.assertEqual(rep["event_micro"]["iou_0.5"]["fp"], 1)
        self.assertEqual(rep["event_micro"]["iou_0.5"]["fn"], 0)
        self.assertAlmostEqual(rep["abstention"]["absent_fp_rate"], 0.5)
        self.assertAlmostEqual(rep["positive_r1"]["r1_at_0.5"], 1.0)
        self.assertLess(rep["calibration"]["presence_brier"], 0.2)

        # Generative parser tests
        p1 = parse_generative_ranges("[[1.5, 4.0], [10.0, 12.5]]", duration=20.0)
        self.assertTrue(p1.raw_valid)
        self.assertEqual(len(p1.spans), 2)
        p2 = parse_generative_ranges("[]", duration=20.0)
        self.assertTrue(p2.raw_valid)
        self.assertEqual(p2.spans, [])
        p3 = parse_generative_ranges("```json\n[[2, 5]]\n```", duration=20.0)
        self.assertFalse(p3.raw_valid)
        self.assertEqual(len(p3.spans), 1)
        p4 = parse_generative_ranges("[10.71, 12.04]", duration=20.0)
        self.assertTrue(p4.raw_valid)
        self.assertEqual(len(p4.spans), 1)
        self.assertAlmostEqual(p4.spans[0].start, 10.71, places=2)
        self.assertAlmostEqual(temporal_iou(TemporalSpan(0, 4), TemporalSpan(2, 6)), 2 / 6)
        self.assertEqual(len(match_spans([TemporalSpan(0, 4)], [TemporalSpan(0, 4)], 0.5)), 1)
        self.assertGreaterEqual(compute_brier(np.array([0.5]), np.array([1.0])), 0.24)
        self.assertGreaterEqual(compute_ece(np.array([0.8]), np.array([0.0])), 0.79)


class TestDatasetBuilderAndFFmpeg(unittest.TestCase):
    def test_timestamp_parsing_and_balanced_builder(self) -> None:
        self.assertAlmostEqual(parse_timestamp_str("00:01:23.5"), 83.5)
        self.assertAlmostEqual(parse_timestamp_str("02:10"), 130.0)
        self.assertAlmostEqual(parse_timestamp_str("14.2s"), 14.2)

        fake_finevideo = {
            "content_metadata": {
                "scenes": [
                    {
                        "activities": [
                            {
                                "description": "Chef slices fresh onions on cutting board",
                                "timestamp": {"start_timestamp": "00:00:02", "end_timestamp": "00:00:08"},
                            },
                            {
                                "description": "Chef slices fresh onions on wooden cutting board",
                                "timestamp": {"start_timestamp": "00:00:20", "end_timestamp": "00:00:26"},
                            },
                        ]
                    }
                ]
            }
        }
        acts = extract_finevideo_activities(fake_finevideo, duration=40.0)
        self.assertEqual(len(acts), 2)

        records = [
            {"video_id": "v1", "source": "fv", "duration": 40.0, "category": "cooking", "video_path": None, "activities": acts},
            {
                "video_id": "v2",
                "source": "fv",
                "duration": 35.0,
                "category": "cooking",
                "video_path": None,
                "activities": [("Baker kneads pizza dough in flour bowl", TemporalSpan(5.0, 15.0))],
            },
        ]
        exs = build_balanced_examples_from_records(records, split="val", seed=42, absent_ratio=0.5)
        kinds = {ex.kind for ex in exs}
        self.assertIn("multi", kinds)
        self.assertIn("single", kinds)
        self.assertIn("absent", kinds)

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "val.jsonl"
            save_examples_jsonl(exs, p)
            loaded = load_examples_jsonl(p)
            self.assertEqual(manifest_sha256(exs), manifest_sha256(loaded))

    @unittest.skipIf(shutil.which("ffmpeg") is None, "ffmpeg not installed in minimal Halo container")
    def test_ffmpeg_extract_and_multi_compose(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            clip_a = tmp_p / "red.mp4"
            clip_b = tmp_p / "blue.mp4"
            # Generate 2 tiny 3-second test MP4 clips via ffmpeg lavfi
            for color, out in (("red", clip_a), ("blue", clip_b)):
                subprocess.run(
                    [
                        "ffmpeg",
                        "-y",
                        "-loglevel",
                        "error",
                        "-f",
                        "lavfi",
                        "-i",
                        f"color=c={color}:s=160x120:d=3:r=24",
                        "-c:v",
                        "libx264",
                        "-pix_fmt",
                        "yuv420p",
                        str(out),
                    ],
                    check=True,
                )
            comp = tmp_p / "composed.mp4"
            out_path, dur, spans = compose_multi_occurrence_sequence(
                [
                    (str(clip_b), 0.0, 2.0, False),
                    (str(clip_a), 0.0, 2.0, True),
                    (str(clip_b), 0.0, 2.0, False),
                    (str(clip_a), 0.0, 2.0, True),
                ],
                comp,
            )
            self.assertAlmostEqual(dur, 8.0, delta=0.2)
            self.assertEqual(len(spans), 2)
            self.assertAlmostEqual(spans[0].start, 2.0, delta=0.1)
            self.assertAlmostEqual(spans[1].start, 6.0, delta=0.1)

            fpaths, fts, d2 = extract_uniform_frames(out_path, tmp_p / "frames", fps=1.0, max_frames=16, max_side=160)
            self.assertEqual(len(fpaths), 8)
            self.assertEqual(len(fts), 8)
            self.assertAlmostEqual(d2, dur, delta=0.2)
            msgs = build_timestamped_frame_messages(fts, "Red screen appears")
            self.assertEqual(len([p for p in msgs[1]["content"] if p["type"] == "image"]), 8)
            msgs_qf = build_timestamped_frame_messages(fts, "Red screen appears", prompt_layout="query_first")
            self.assertEqual(len([p for p in msgs_qf[1]["content"] if p["type"] == "image"]), 8)
            self.assertIn("Event query: Red screen appears", msgs_qf[1]["content"][0]["text"])
            self.assertIn("Confirm all intervals", msgs_qf[1]["content"][-1]["text"])

    def test_qvhighlights_loader_and_domain_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            vdir = tmp_p / "videos"
            vdir.mkdir()
            (vdir / "vidA.mp4").write_bytes(b"")
            (vdir / "vidB.mp4").write_bytes(b"")
            jsonl = tmp_p / "val.jsonl"
            jsonl.write_text(
                '{"qid": 1, "query": "Woman talking", "duration": 150, "vid": "vidA", "relevant_windows": [[10, 30], [80, 100]]}\n'
                '{"qid": 2, "query": "Man biking", "duration": 150, "vid": "vidB", "relevant_windows": [[40, 60]]}\n',
                encoding="utf-8",
            )
            recs = load_qvhighlights_records(jsonl, vdir)
            self.assertEqual(len(recs), 2)
            # Multi-span video should be prioritized first
            self.assertEqual(recs[0]["video_id"], "vidA")
            exs = build_balanced_examples_from_records(recs, split="test", seed=42, absent_ratio=0.35)
            self.assertTrue(any(ex.kind == "multi" and len(ex.gold_spans) == 2 for ex in exs))
            preds = [TemporalDecisionOutput(0.9 if ex.gold_spans else 0.1, ex.gold_spans) for ex in exs]
            rep = evaluate_predictions(exs, preds)
            self.assertIn("qvhighlights", rep["by_domain"])
            self.assertEqual(rep["by_domain"]["qvhighlights"]["iou_0.5"]["f1"], 1.0)


class TestMultilayerFusionAndCheckpointedTap(unittest.TestCase):
    def test_multilayer_head_local_conv_and_checkpointed_grad_flow(self) -> None:
        torch.manual_seed(12)

        class _CheckpointedLayer(torch.nn.Module):
            def __init__(self, dim: int) -> None:
                super().__init__()
                self.lin = torch.nn.Linear(dim, dim)

            def _impl(self, x: torch.Tensor) -> torch.Tensor:
                return x + 0.1 * torch.tanh(self.lin(x))

            def forward(self, x: torch.Tensor) -> tuple[torch.Tensor]:
                out = torch.utils.checkpoint.checkpoint(self._impl, x, use_reentrant=False)
                return (out,)

        class _FakeVLM(torch.nn.Module):
            def __init__(self, dim: int, n_layers: int) -> None:
                super().__init__()
                self.model = torch.nn.Module()
                self.model.language_model = torch.nn.Module()
                self.model.language_model.layers = torch.nn.ModuleList([_CheckpointedLayer(dim) for _ in range(n_layers)])

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                for layer in self.model.language_model.layers:
                    x = layer(x)[0]
                return x

        dim = 64
        vlm = _FakeVLM(dim=dim, n_layers=6)
        layers = resolve_language_layers(vlm)
        self.assertEqual(len(layers), 6)

        vs, ve, img = 248053, 248054, 248056
        seq = [10, 11, vs, img, img, ve, 12, vs, img, img, ve, 13, vs, img, img, ve, 20, 21, 22]
        input_ids = torch.tensor([seq], dtype=torch.long)
        attn_mask = torch.ones_like(input_ids)
        x_in = torch.randn(1, len(seq), dim, requires_grad=True)

        cfg = TemporalDecisionConfig(
            backbone_dim=dim,
            head_dim=32,
            num_heads=4,
            num_layers=2,
            feature_layers=(-5, -3, -1),
            use_local_conv=True,
            prompt_layout="query_first",
        )
        head = TemporalDecisionHead(cfg)
        loss_fn = TemporalDecisionLoss()

        with HiddenStateTap(layers, cfg.feature_layers, expected_dim=dim) as tap:
            last_h = vlm(x_in)
            tapped = tap.get_states(fallback_last=last_h)

        # Also test Qwen4 Hyper-Connections (hc_count=4 -> intermediate output width 4*D collapsed to D)
        hc_layers = torch.nn.ModuleList([torch.nn.Linear(dim, dim * 4) for _ in range(4)])
        with HiddenStateTap(hc_layers, (-3, -1), expected_dim=dim) as hc_tap:
            for lyr in hc_layers:
                _ = lyr(x_in)
            hc_states = hc_tap.get_states(fallback_last=x_in)
        self.assertEqual(tuple(hc_states[0].shape), (1, len(seq), dim))
        self.assertEqual(tuple(hc_states[1].shape), (1, len(seq), dim))

        feats = extract_multilayer_temporal_features(
            tapped, input_ids, attn_mask, vision_start_token_id=vs, vision_end_token_id=ve
        )
        self.assertEqual(tuple(feats.frame_states.shape), (1, 3, 3, dim))
        self.assertEqual(tuple(feats.decision_state.shape), (1, 3, dim))

        ts = torch.tensor([[1.0, 2.0, 3.0]])
        durs = torch.tensor([4.0])
        out = head(
            feats.frame_states,
            ts,
            durs,
            feats.query_states,
            feats.decision_state,
            frame_mask=feats.frame_mask,
            query_mask=feats.query_mask,
        )
        targets = build_bin_targets(ts, [[(0.8, 2.2)]], frame_mask=feats.frame_mask)
        loss = loss_fn(out, targets, frame_mask=feats.frame_mask)["loss"]
        loss.backward()

        # Verify gradients flow through checkpointed tapped layers AND layer fusion weights AND local conv!
        self.assertIsNotNone(layers[1].lin.weight.grad)
        self.assertGreater(float(layers[1].lin.weight.grad.abs().sum()), 0.0)
        self.assertIsNotNone(layers[5].lin.weight.grad)
        self.assertGreater(float(layers[5].lin.weight.grad.abs().sum()), 0.0)
        self.assertIsNotNone(head.frame_layer_logits.grad)
        self.assertGreater(float(head.frame_layer_logits.grad.abs().sum()), 0.0)
        self.assertIsNotNone(head.blocks[0].local_pw.weight.grad)

        with tempfile.TemporaryDirectory() as tmp:
            head.save_pretrained(tmp)
            reloaded = TemporalDecisionHead.from_pretrained(tmp)
            self.assertEqual(reloaded.config.feature_layers, (-5, -3, -1))
            self.assertTrue(reloaded.config.use_local_conv)
            self.assertEqual(reloaded.config.prompt_layout, "query_first")
            head.eval()
            reloaded.eval()
            with torch.no_grad():
                o1 = head(feats.frame_states, ts, durs, feats.query_states, feats.decision_state)
                o2 = reloaded(feats.frame_states, ts, durs, feats.query_states, feats.decision_state)
            self.assertTrue(torch.allclose(o1["active_logits"], o2["active_logits"], atol=1e-6))


class TestHaloArm4TrainerAndGeneralCheck(unittest.TestCase):
    def test_yaml_config_and_lora_target_discovery(self) -> None:
        from halo.configs.temporal_decision import TemporalDecisionTrainingConfig
        from halo.trainers.temporal_decision import discover_qwen4_language_lora_targets

        repo_root = Path(__file__).resolve().parents[3]
        yaml_path = repo_root / "examples/sft/qwen4/qwen4-35b-a3b-1gpu-temporal-s1.yaml"
        cfg = TemporalDecisionTrainingConfig.from_yaml_and_cli([str(yaml_path), "--seed=99", "--lora_r=8"])
        self.assertEqual(cfg.seed, 99)
        self.assertEqual(cfg.lora_r, 8)
        self.assertEqual(cfg.feature_layers, [-17, -9, -1])
        self.assertEqual(cfg.prompt_layout, "query_first")
        self.assertTrue(cfg.use_local_conv)

        # Build a miniature mock Qwen4 VLM with visual + language_model + indexer + lm_head
        class _MockQwen4(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.model = torch.nn.Module()
                self.model.visual = torch.nn.Module()
                self.model.visual.q_proj = torch.nn.Linear(8, 8)
                self.model.language_model = torch.nn.Module()
                layer0 = torch.nn.Module()
                layer0.self_attn = torch.nn.Module()
                layer0.self_attn.q_proj = torch.nn.Linear(8, 8)
                layer0.self_attn.indexer = torch.nn.Module()
                layer0.self_attn.indexer.index_qk_proj = torch.nn.Linear(8, 8)
                layer1 = torch.nn.Module()
                layer1.linear_attn = torch.nn.Module()
                layer1.linear_attn.in_proj_qkv = torch.nn.Linear(8, 8)
                layer1.linear_attn.out_proj = torch.nn.Linear(8, 8)
                self.model.language_model.layers = torch.nn.ModuleList([layer0, layer1])
                self.lm_head = torch.nn.Linear(8, 16)

        mock = _MockQwen4()
        targets = discover_qwen4_language_lora_targets(mock, cfg.lora_target_modules)
        self.assertEqual(
            sorted(targets),
            [
                "model.language_model.layers.0.self_attn.q_proj",
                "model.language_model.layers.1.linear_attn.in_proj_qkv",
                "model.language_model.layers.1.linear_attn.out_proj",
            ],
        )

    def test_general_check_verifiers(self) -> None:
        from competition.temporal_s1.general_check import GENERAL_CHECK_ITEMS, score_general_check_response

        self.assertEqual(len(GENERAL_CHECK_ITEMS), 40)
        by_id = {it.item_id: it for it in GENERAL_CHECK_ITEMS}
        self.assertTrue(score_general_check_response(by_id["if_01"], '{"city": "Lima", "country": "Peru"}'))
        self.assertFalse(score_general_check_response(by_id["if_01"], '{"city": "Cusco", "country": "Peru"}'))
        self.assertTrue(score_general_check_response(by_id["if_02"], "Clear bright blue"))
        self.assertFalse(score_general_check_response(by_id["if_02"], "Clear bright blue."))
        self.assertTrue(score_general_check_response(by_id["if_04"], "Cold rain falls on dark asphalt today."))
        self.assertFalse(score_general_check_response(by_id["if_04"], "The rain falls gently."))
        self.assertTrue(score_general_check_response(by_id["math_01"], "23*19 = 437, 437-37 = 400. Final: 400"))
        self.assertFalse(score_general_check_response(by_id["math_01"], "Final: 399"))
        self.assertTrue(score_general_check_response(by_id["know_01"], "B"))
        self.assertTrue(
            score_general_check_response(
                by_id["tool_01"], '{"name": "get_weather", "arguments": {"city": "Paris", "units": "metric"}}'
            )
        )
        self.assertFalse(
            score_general_check_response(
                by_id["tool_01"], '{"name": "get_weather", "arguments": {"city": "London", "units": "metric"}}'
            )
        )


if __name__ == "__main__":
    unittest.main()
