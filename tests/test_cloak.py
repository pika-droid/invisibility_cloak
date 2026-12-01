from contextlib import ExitStack
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import invisibility_cloak as app


class CloakTests(unittest.TestCase):
    def test_red_across_hue_boundary(self):
        hsv = np.full((80, 80, 3), (179, 230, 160), np.uint8)
        hsv[:, 40:, 0] = 1
        frame = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        self.assertEqual(app.cloth_alpha(frame).min(), 1)
        hsv[:, :, 0] = 60
        self.assertEqual(app.cloth_alpha(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)).max(), 0)

    def test_red_replaced_other_colors_preserved(self):
        frame = np.zeros((80, 120, 3), np.uint8)
        frame[:, :40] = (0, 0, 220)
        frame[:, 40:80] = (0, 200, 0)
        frame[:, 80:] = (100, 100, 100)
        background = np.full_like(frame, (180, 40, 20))
        alpha = app.cloth_alpha(frame)
        output = app.composite(frame, background, alpha)
        np.testing.assert_array_equal(output[40, 20], background[40, 20])
        np.testing.assert_array_equal(output[40, 60:], frame[40, 60:])

    def test_cleanup_removes_speckle_and_feathers_edges(self):
        frame = np.zeros((80, 80, 3), np.uint8)
        frame[20:60, 20:60] = (0, 0, 220)
        frame[5, 5] = (0, 0, 220)
        alpha = app.cloth_alpha(frame)
        self.assertEqual(alpha[5, 5], 0)
        self.assertEqual(alpha[40, 40], 1)
        self.assertTrue(np.any((alpha > 0) & (alpha < 1)))
        self.assertTrue(np.isfinite(alpha).all())

    def test_composite_blend_and_shape_validation(self):
        frame = np.zeros((4, 4, 3), np.uint8)
        background = np.full_like(frame, 200)
        output = app.composite(frame, background, np.full((4, 4), 0.25))
        np.testing.assert_array_equal(output, np.full_like(frame, 50))
        with self.assertRaises(ValueError):
            app.composite(frame, background[:2], np.zeros((4, 4)))

    def test_countdown_median_and_recapture(self):
        capture = app.BackgroundCapture(countdown=2, samples=3)
        frame = np.full((4, 4, 3), 40, np.uint8)
        capture.start(10)
        self.assertFalse(capture.update(frame, 11.9))
        self.assertEqual(len(capture.frames), 0)
        self.assertFalse(capture.update(frame, 12))
        self.assertFalse(capture.update(np.full_like(frame, 255), 12.1))
        self.assertTrue(capture.update(frame, 12.2))
        np.testing.assert_array_equal(capture.background, frame)
        self.assertFalse(capture.active)
        self.assertEqual(len(capture.frames), 0)
        capture.start(20)
        capture.update(np.zeros_like(frame), 22)
        capture.start(23)
        self.assertEqual(len(capture.frames), 0)
        np.testing.assert_array_equal(capture.background, frame)

    def test_capture_owns_frames_and_handles_shape_change(self):
        capture = app.BackgroundCapture(countdown=0, samples=2)
        capture.start(0)
        frame = np.full((4, 4, 3), 50, np.uint8)
        capture.update(frame, 0)
        frame[:] = 0
        np.testing.assert_array_equal(capture.frames[0], np.full_like(frame, 50))
        larger = np.full((8, 8, 3), 80, np.uint8)
        self.assertFalse(capture.update(larger, 1))
        self.assertTrue(capture.update(larger, 2))
        np.testing.assert_array_equal(capture.background, larger)

    def test_red_felt_preserved_while_peach_and_pink_are_rejected(self):
        # Peach and pink examples previously passed the broader red preset.
        examples = [(5, 130, 240, False), (10, 180, 220, False),
                    (0, 185, 180, False), (177, 190, 180, False),
                    (5, 230, 180, False), (173, 230, 180, False),
                    (177, 120, 240, False), (168, 220, 220, False),
                    (0, 240, 210, True), (177, 236, 148, True),
                    (178, 216, 45, True), (0, 255, 20, False)]
        for hue, sat, value, expected in examples:
            with self.subTest(hue=hue, saturation=sat, value=value):
                frame = cv2.cvtColor(np.full((100, 100, 3), (hue, sat, value), np.uint8),
                                     cv2.COLOR_HSV2BGR)
                self.assertEqual(bool(app.cloth_alpha(frame)[50, 50]), expected)

    def test_key_from_bgr_patch_and_presets(self):
        green = np.full((12, 12, 3), (0, 200, 0), np.uint8)
        key = app.key_from_bgr_patch(green)
        self.assertEqual(key.name, "custom")
        frame = np.zeros((80, 80, 3), np.uint8)
        frame[20:60, 20:60] = (0, 200, 0)
        self.assertEqual(app.cloth_alpha(frame, key)[40, 40], 1)
        self.assertEqual(app.cloth_alpha(frame, app.PRESETS["green"])[40, 40], 1)
        self.assertEqual(app.cloth_alpha(frame, app.PRESETS["blue"]).max(), 0)
        red_wrap = np.full((12, 12, 3), (0, 0, 220), np.uint8)
        wrap_key = app.key_from_bgr_patch(red_wrap)
        self.assertEqual(len(wrap_key.hue_ranges), 2)
        with self.assertRaises(ValueError):
            app.key_from_bgr_patch(np.zeros((0, 0, 3), np.uint8))

    def test_half_res_and_min_area_filter(self):
        frame = np.zeros((240, 320, 3), np.uint8)
        frame[40:200, 120:280] = (0, 0, 220)
        frame[10:25, 10:25] = (0, 0, 220)
        alpha = app.cloth_alpha(frame, half_res=True, min_area=1000)
        self.assertEqual(alpha.shape, (240, 320))
        self.assertEqual(alpha[17, 17], 0)
        self.assertGreater(alpha[120, 200], 0.99)

    def test_lab_shadow_boost_and_alpha_smoother(self):
        # Slightly desaturated red (HSV S=165 < 200) caught by LAB a* boost, neutral gray rejected.
        frame = np.full((80, 80, 3), (120, 120, 120), np.uint8)
        frame[20:60, 20:60] = (55, 55, 175)
        self.assertEqual(app.cloth_alpha(frame, lab_boost=False)[40, 40], 0)
        self.assertEqual(app.cloth_alpha(frame, lab_boost=True)[40, 40], 1)
        self.assertEqual(app.cloth_alpha(frame, lab_boost=True)[5, 5], 0)

        smoother = app.AlphaSmoother(blend=0.5)
        ones = np.ones((4, 4), np.float32)
        zeros = np.zeros((4, 4), np.float32)
        np.testing.assert_array_equal(smoother.update(zeros), zeros)
        np.testing.assert_array_equal(smoother.update(ones), ones)
        np.testing.assert_allclose(smoother.update(zeros), np.full((4, 4), 0.5))
        smoother.reset()
        np.testing.assert_array_equal(smoother.update(ones), ones)

    def test_save_and_load_background_and_camera_help(self):
        with tempfile.TemporaryDirectory() as tmp:
            bg_path = Path(tmp) / "bg.png"
            bg = np.full((20, 30, 3), (40, 80, 120), np.uint8)
            app.save_background(bg_path, bg)
            np.testing.assert_array_equal(app.load_background(bg_path), bg)
        self.assertIn("System Settings", app.camera_help(0, platform="darwin"))
        self.assertIn("Privacy & security", app.camera_help(0, platform="win32"))
        self.assertIn("/dev/video*", app.camera_help(0, platform="linux"))


class AppTests(unittest.TestCase):
    def setup_app(self, stack):
        camera = stack.enter_context(patch.object(cv2, "VideoCapture")).return_value
        camera.isOpened.return_value = True
        frame = np.full((120, 160, 3), (100, 40, 20), np.uint8)
        frame[:, :80] = (30, 20, 10)
        camera.read.return_value = (True, frame)
        for name in ("namedWindow", "resizeWindow", "destroyWindow"):
            stack.enter_context(patch.object(cv2, name))
        stack.enter_context(patch.object(app, "chip"))
        show = stack.enter_context(patch.object(cv2, "imshow"))
        destroy = stack.enter_context(patch.object(cv2, "destroyAllWindows"))
        keys = stack.enter_context(patch.object(cv2, "waitKey", return_value=ord("q")))
        stack.enter_context(patch.object(cv2, "getWindowProperty", return_value=1))
        return camera, frame, show, destroy, keys

    def test_self_test_never_opens_camera(self):
        with patch.object(cv2, "VideoCapture") as camera:
            self.assertEqual(app.run(["--self-test"]), 0)
            camera.assert_not_called()

    def test_real_loop_captures_clean_mirrored_background(self):
        with ExitStack() as stack:
            camera, frame, show, destroy, keys = self.setup_app(stack)
            keys.side_effect = [ord("b"), -1, ord("q")]
            blend = stack.enter_context(patch.object(app, "composite", wraps=app.composite))
            self.assertEqual(app.run(["--classic", "--countdown", "0", "--samples", "1"]), 0)
            self.assertEqual(blend.call_count, 3)
            np.testing.assert_array_equal(blend.call_args.args[1], cv2.flip(frame, 1))
            np.testing.assert_array_equal(show.call_args.args[1], cv2.flip(frame, 1))
            camera.release.assert_called_once()
            destroy.assert_called_once()

    def test_automatic_setup_and_default_red_without_setup_keys(self):
        with ExitStack() as stack:
            _camera, background, _show, _destroy, keys = self.setup_app(stack)
            cloth = cv2.cvtColor(np.full_like(background, (179, 230, 160)), cv2.COLOR_HSV2BGR)
            _camera.read.side_effect = [(True, background), (True, cloth)]
            keys.side_effect = [-1, ord("q")]
            blend = stack.enter_context(patch.object(app, "composite", wraps=app.composite))
            self.assertEqual(app.run(["--classic", "--countdown", "0", "--samples", "1"]), 0)
            self.assertEqual(blend.call_count, 2)
            np.testing.assert_array_equal(blend.call_args.args[1], cv2.flip(background, 1))
            self.assertEqual(blend.call_args.args[2].min(), 1)

    def test_mask_toggle_shows_mask_and_closes_window(self):
        with ExitStack() as stack:
            _camera, frame, show, _destroy, keys = self.setup_app(stack)
            keys.side_effect = [ord("m"), ord("m"), ord("q")]
            self.assertEqual(app.run(["--classic", "--countdown", "0", "--samples", "1"]), 0)
            masks = [call.args[1] for call in show.call_args_list if call.args[0] == app.MASK]
            self.assertTrue(masks)
            expected_mask = (app.cloth_alpha(cv2.flip(frame, 1)) * 255).astype(np.uint8)
            np.testing.assert_array_equal(masks[0], expected_mask)
            cv2.destroyWindow.assert_called_once_with(app.MASK)

    def test_escape_and_window_close_release_camera(self):
        for key, visible in [(27, 1), (-1, 0)]:
            with self.subTest(key=key), ExitStack() as stack:
                camera, _frame, _show, destroy, keys = self.setup_app(stack)
                keys.return_value = key
                cv2.getWindowProperty.return_value = visible
                self.assertEqual(app.run(["--classic"]), 0)
                camera.release.assert_called_once()
                destroy.assert_called_once()

    def test_camera_errors_release_resources(self):
        for failure in ("open", "read", "processing"):
            with self.subTest(failure=failure), ExitStack() as stack:
                camera, _frame, _show, destroy, _keys = self.setup_app(stack)
                if failure == "open":
                    camera.isOpened.return_value = False
                elif failure == "read":
                    camera.read.return_value = (False, None)
                else:
                    stack.enter_context(
                        patch.object(app, "cloth_alpha", side_effect=RuntimeError("test error"))
                    )
                self.assertEqual(app.run(["--classic"]), 1)
                camera.release.assert_called_once()
                destroy.assert_called_once()

    def test_invalid_capture_settings(self):
        for args in (["--samples", "0"], ["--countdown", "nan"], ["--width", "0"]):
            with self.subTest(args=args), patch.object(cv2, "VideoCapture") as camera:
                with self.assertRaises(SystemExit) as error:
                    app.run(args)
                self.assertEqual(error.exception.code, 2)
                camera.assert_not_called()

    def test_save_load_bg_and_record_flags(self):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            tmp_path = Path(tmp)
            bg_path = tmp_path / "room.png"
            rec_out = tmp_path / "classic_rec.mp4"
            _camera, frame, _show, _destroy, keys = self.setup_app(stack)
            keys.side_effect = [ord("r"), ord("r"), ord("q")]
            stack.enter_context(patch.object(app, "make_export_path", return_value=rec_out))
            args = ["--classic", "--countdown", "0", "--samples", "1", "--save-bg", str(bg_path)]
            self.assertEqual(app.run(args), 0)
            self.assertTrue(bg_path.exists())
            self.assertTrue(rec_out.exists())
            self.assertGreater(rec_out.stat().st_size, 500)

            keys.side_effect = [ord("q")]
            blend = stack.enter_context(patch.object(app, "composite", wraps=app.composite))
            self.assertEqual(app.run(["--classic", "--load-bg", str(bg_path)]), 0)
            self.assertEqual(blend.call_count, 1)
            np.testing.assert_array_equal(blend.call_args.args[1], cv2.flip(frame, 1))

    def test_default_run_delegates_to_studio_ui(self):
        import invisibility_cloak.ui as cloak_ui
        with patch.object(cloak_ui, "launch_studio", return_value=0) as launch:
            self.assertEqual(app.run([]), 0)
            launch.assert_called_once()


class EffectsTests(unittest.TestCase):
    def test_largest_component_and_bg_diff_gate(self):
        import invisibility_cloak.effects as fx
        mask = np.zeros((60, 60), np.float32)
        mask[5:10, 5:10] = 1.0  # 25 px
        mask[20:50, 20:50] = 0.9  # 900 px
        largest = fx.largest_component_mask(mask, min_area=50)
        self.assertEqual(largest[7, 7], 0.0)
        self.assertAlmostEqual(float(largest[35, 35]), 0.9, places=5)

        bg = np.full((40, 40, 3), 100, np.uint8)
        frame = bg.copy()
        frame[15:30, 15:30] = (0, 0, 240)
        alpha = np.ones((40, 40), np.float32)
        gated = fx.bg_diff_gate(frame, bg, alpha, threshold=20)
        self.assertEqual(gated[5, 5], 0.0)
        self.assertEqual(gated[22, 22], 1.0)

    def test_skin_guard_exposure_shift_and_spill(self):
        import invisibility_cloak.effects as fx
        # Warm skin-tone patch in BGR -> YCrCb inside (133..173, 77..127)
        frame = np.full((60, 60, 3), (30, 30, 30), np.uint8)
        frame[20:40, 20:40] = (130, 155, 200)
        alpha = np.ones((60, 60), np.float32)
        guarded = fx.apply_skin_guard(alpha, frame)
        self.assertEqual(guarded[30, 30], 0.0)
        self.assertEqual(guarded[5, 5], 1.0)

        bg = np.full((40, 40, 3), (50, 50, 50), np.uint8)
        bright = np.full((40, 40, 3), (75, 75, 75), np.uint8)
        matched = fx.match_exposure(bright, bg, np.zeros((40, 40), np.float32))
        np.testing.assert_allclose(matched, bright, atol=2)

        rng = np.random.default_rng(7)
        base = rng.integers(0, 255, (80, 80, 3), dtype=np.uint8)
        shifted = np.roll(base, shift=6, axis=1)
        _dx, _dy, mag = fx.estimate_camera_shift(shifted, base)
        self.assertGreater(mag, 4.5)

        spill_frame = np.full((20, 20, 3), (0, 0, 255), np.uint8)
        band_alpha = np.full((20, 20), 0.5, np.float32)
        despilled = fx.suppress_spill(spill_frame, band_alpha)
        hsv_orig = cv2.cvtColor(spill_frame, cv2.COLOR_BGR2HSV)[0, 0, 1]
        hsv_new = cv2.cvtColor(despilled, cv2.COLOR_BGR2HSV)[0, 0, 1]
        self.assertLess(hsv_new, hsv_orig)

    def test_apply_effect_modes_and_invalid(self):
        import invisibility_cloak.effects as fx
        frame = np.full((40, 40, 3), (20, 20, 20), np.uint8)
        bg = np.full((40, 40, 3), (200, 100, 50), np.uint8)
        alpha = np.zeros((40, 40), np.float32)
        alpha[10:30, 10:30] = 1.0
        for mode in ("invisible", "predator", "ghost", "edge_glow"):
            out = fx.apply_effect(frame, bg, alpha, mode, opacity=0.6, phase=1.2)
            self.assertEqual(out.shape, frame.shape)
            self.assertEqual(out.dtype, np.uint8)
        ghost = fx.apply_effect(frame, bg, alpha, "ghost", opacity=0.5)
        self.assertLess(int(ghost[20, 20, 0]), int(bg[20, 20, 0]))
        with self.assertRaises(ValueError):
            fx.apply_effect(frame, bg, alpha, "unknown_mode")

    def test_paced_recorder_portal_and_config(self):
        import invisibility_cloak.effects as fx
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            out_mp4 = tmp_path / "out.mp4"
            rec = fx.PacedVideoRecorder(out_mp4, 64, 48, fps=30.0)
            frame = np.zeros((48, 64, 3), np.uint8)
            self.assertEqual(rec.write(frame, now=0.0), 1)
            self.assertEqual(rec.write(frame, now=0.1), 3)
            rec.release()
            self.assertTrue(out_mp4.exists())
            self.assertGreater(out_mp4.stat().st_size, 500)

            writer_mock = patch.object(cv2, "VideoWriter").start()
            self.addCleanup(patch.stopall)
            writer_mock.return_value.isOpened.return_value = True
            fb_rec = fx.PacedVideoRecorder(
                tmp_path / "fb.mp4", 64, 48, fps=30.0, prefer_ffmpeg=False
            )
            self.assertEqual(fb_rec.write(frame, now=0.0), 1)
            fb_rec.release()
            writer_mock.return_value.release.assert_called_once()

            img_path = tmp_path / "portal.png"
            cv2.imwrite(str(img_path), np.full((20, 30, 3), (10, 200, 30), np.uint8))
            portal = fx.PortalSource(img_path)
            pframe = portal.read_frame(64, 48)
            self.assertEqual(pframe.shape, (48, 64, 3))
            portal.release()
            with self.assertRaises(RuntimeError):
                fx.PortalSource(tmp_path / "missing.png")

            cfg_path = tmp_path / "cfg.json"
            fx.save_config(
                cfg_path,
                {"color_key": app.PRESETS["green"], "min_sat": 120, "single_cloak": True},
            )
            loaded = fx.load_config(cfg_path)
            self.assertEqual(loaded["min_sat"], 120)
            self.assertTrue(loaded["single_cloak"])
            self.assertEqual(loaded["color_key"]["name"], "green")


class MLTests(unittest.TestCase):
    def test_registry_lazy_loading_success_and_error(self):
        import time

        import invisibility_cloak.ml as ml
        with tempfile.TemporaryDirectory() as tmp:
            reg = ml.MLRegistry(log_dir=Path(tmp))
            self.assertIn(reg.device, ("cuda", "cpu"))

            calls = 0

            def ok_factory(dev):
                nonlocal calls
                calls += 1
                return {"dev": dev}

            self.assertIsNone(reg.get_or_load_async("ok", ok_factory, "OkTest"))
            for _ in range(50):
                if not reg.is_loading("ok"):
                    break
                time.sleep(0.01)
            loaded = reg.get_or_load_async("ok", ok_factory, "OkTest")
            self.assertIsNotNone(loaded)
            self.assertEqual(calls, 1)

            err_model = reg.get_or_load_async(
                "fail",
                lambda _d: (_ for _ in ()).throw(RuntimeError("boom")),
                "FailTest",
            )
            self.assertIsNone(err_model)
            for _ in range(50):
                if not reg.is_loading("fail"):
                    break
                time.sleep(0.01)
            self.assertIn("boom", reg.get_error("fail") or "")

            # Verify retry after cooldown
            import os
            self.assertEqual(os.environ.get("HF_DEACTIVATE_ASYNC_LOAD"), "1")
            retry_reg = ml.MLRegistry(retry_cooldown=0.0, log_dir=Path(tmp))
            retry_reg.get_or_load_async(
                "r",
                lambda _d: (_ for _ in ()).throw(RuntimeError("tmp")),
                "Retry",
            )
            for _ in range(50):
                if not retry_reg.is_loading("r"):
                    break
                time.sleep(0.01)
            self.assertIsNone(retry_reg.get_or_load_async("r", ok_factory, "Retry"))
            for _ in range(50):
                if not retry_reg.is_loading("r"):
                    break
                time.sleep(0.01)
            self.assertIsNotNone(retry_reg.get_or_load_async("r", ok_factory, "Retry"))

    def test_gesture_hold_cooldown_and_landmarks(self):
        import invisibility_cloak.ml as ml
        ctrl = ml.GestureController(cooldown=3.0)
        self.assertIsNone(ctrl.update_gesture("snapshot", 0.0))
        self.assertIsNone(ctrl.update_gesture("snapshot", 0.4))
        self.assertEqual(ctrl.update_gesture("snapshot", 0.7), "snapshot")
        self.assertIsNone(ctrl.update_gesture("snapshot", 1.0))
        self.assertIsNone(ctrl.update_gesture("snapshot", 2.0))
        self.assertIsNone(ctrl.update_gesture("recapture", 4.0))
        self.assertEqual(ctrl.update_gesture("recapture", 5.1), "recapture")

        class Pt:
            def __init__(self, y):
                self.y = y

        def make_hand(up_indices):
            pts = [Pt(0.8) for _ in range(21)]
            # PIP joints at 0.6; tips at 0.2 if up else 0.9
            for pip, tip in ((6, 8), (10, 12), (14, 16), (18, 20), (3, 4)):
                pts[pip] = Pt(0.6)
                pts[tip] = Pt(0.2 if tip in up_indices else 0.9)
            pts[5] = Pt(0.6)
            return pts

        self.assertEqual(ctrl.classify_landmarks(make_hand({8, 12})), "snapshot")
        self.assertEqual(ctrl.classify_landmarks(make_hand({8, 12, 16, 20})), "recapture")
        self.assertEqual(ctrl.classify_landmarks(make_hand({4})), "record")
        self.assertIsNone(ctrl.classify_landmarks(make_hand(set())))

    def test_sam_text_depth_and_lama_mocked(self):
        import types

        import invisibility_cloak.ml as ml

        fake_mask = np.zeros((20, 20), np.float32)
        fake_mask[5:15, 5:15] = 1.0

        class FakeMasks:
            def __init__(self) -> None:
                self.data = [fake_mask]

        class FakeResult:
            masks = FakeMasks()

        class FakeSAM:
            def __init__(self, _name):
                self.calls = []

            def to(self, _dev):
                return self

            def __call__(self, _frame, **kwargs):
                self.calls.append(kwargs)
                return [FakeResult()]

        fake_ultralytics = types.SimpleNamespace(SAM=FakeSAM)
        with patch.dict("sys.modules", {"ultralytics": fake_ultralytics}):
            sam = ml.SAMClickSegmenter(device="cpu")
            frame = np.zeros((20, 20, 3), np.uint8)
            self.assertIsNone(sam.segment(frame))
            sam.set_point(10, 10)
            alpha1 = sam.segment(frame)
            self.assertGreater(float(alpha1[10, 10]), 0.8)
            self.assertIsNotNone(sam.last_box)
            sam.segment(frame)
            self.assertIn("bboxes", sam.model.calls[-1])
            self.assertEqual(sam.model.calls[-1]["device"], "cpu")

        # DepthGatedDetector.gate_alpha without loading real weights
        det = object.__new__(ml.DepthGatedDetector)
        closeness = np.zeros((20, 20), np.float32)
        closeness[0:10, :] = 0.9
        closeness[10:20, :] = 0.1
        det.estimate_closeness = lambda _f: closeness
        gated = det.gate_alpha(
            np.zeros((20, 20, 3), np.uint8),
            np.ones((20, 20), np.float32),
            depth_cutoff=0.4,
        )
        self.assertEqual(float(gated[5, 5]), 1.0)
        self.assertEqual(float(gated[15, 5]), 0.0)

        # LamaInpainter caching & refresh throttling
        from PIL import Image
        lama = object.__new__(ml.LamaInpainter)
        lama.device = "cpu"
        lama._cached_bg = None
        lama._last_mask = None
        lama._frame_counter = 0
        lama_calls = 0

        def fake_lama(img_pil, _mask_pil):
            nonlocal lama_calls
            lama_calls += 1
            return Image.fromarray(np.full((20, 20, 3), 80, np.uint8))

        lama.model = fake_lama
        frame = np.zeros((20, 20, 3), np.uint8)
        alpha = np.zeros((20, 20), np.float32)
        alpha[4:16, 4:16] = 1.0
        bg1 = lama.inpaint(frame, alpha, refresh_every=4)
        bg2 = lama.inpaint(frame, alpha, refresh_every=4)
        self.assertEqual(lama_calls, 1)
        np.testing.assert_array_equal(bg1, bg2)


class StudioControllerTests(unittest.TestCase):
    def test_studio_modes_toggles_and_click_calibration(self):
        import invisibility_cloak.ui as cloak_ui
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ctrl = cloak_ui.StudioController(
                app, config_path=tmp_path / "cfg.json", log_dir=tmp_path / "logs"
            )
            bg = np.full((60, 80, 3), (120, 60, 30), np.uint8)
            ctrl.capture.background = bg
            frame = bg.copy()
            frame[15:45, 20:60] = (0, 0, 220)

            out, alpha = ctrl.process_frame(frame, now=1.0)
            self.assertEqual(out.shape, frame.shape)
            self.assertGreater(float(alpha[30, 40]), 0.9)

            ctrl.set_detection_mode("Color: Green Screen")
            ctrl.effect_mode = "Edge Glow (Portal)"
            ctrl.single_cloak = True
            ctrl.bg_diff_gate = True
            out2, alpha2 = ctrl.process_frame(frame, now=2.0)
            self.assertEqual(out2.shape, frame.shape)
            self.assertLess(float(alpha2[30, 40]), 0.5)

            ctrl.handle_click(frame, 40, 30, now=3.0)
            self.assertEqual(ctrl.detection_mode, "Color: Custom (Click Cloth)")
            ctrl.save_current_config()

            ctrl2 = cloak_ui.StudioController(
                app, config_path=tmp_path / "cfg.json", log_dir=tmp_path / "logs"
            )
            self.assertTrue(ctrl2.single_cloak)
            self.assertTrue(ctrl2.bg_diff_gate)

            # Portal, skip_countdown, reset_color, and close
            portal_img = tmp_path / "portal.png"
            cv2.imwrite(str(portal_img), np.full((60, 80, 3), (10, 220, 40), np.uint8))
            ctrl.set_portal_path(portal_img)
            self.assertEqual(ctrl.background_mode, "Custom Portal (Image / Video)")
            out_p, _ = ctrl.process_frame(frame, now=4.0)
            self.assertEqual(out_p.shape, frame.shape)

            ctrl.skip_countdown(frame)
            self.assertFalse(ctrl.capture.active)
            ctrl.reset_color()
            self.assertEqual(ctrl.detection_mode, "Color: Red Felt")
            ctrl.close()
            self.assertIsNone(ctrl.portal)

    def test_studio_controller_thread_safety(self):
        import threading

        import invisibility_cloak.ui as cloak_ui
        with tempfile.TemporaryDirectory() as tmp:
            ctrl = cloak_ui.StudioController(
                app, config_path=Path(tmp) / "cfg.json", log_dir=Path(tmp) / "logs"
            )
            frame = np.full((60, 80, 3), (0, 0, 220), np.uint8)
            ctrl.capture.background = np.full((60, 80, 3), (80, 80, 80), np.uint8)
            errors = []

            def worker():
                try:
                    for i in range(25):
                        ctrl.process_frame(frame, now=float(i))
                except Exception as exc:
                    errors.append(exc)

            t = threading.Thread(target=worker)
            t.start()
            for i in range(15):
                ctrl.handle_click(frame, 40, 30, now=float(i))
                ctrl.set_detection_mode("Color: Red Felt")
            t.join(timeout=5.0)
            ctrl.close()
            self.assertEqual(errors, [])

    def test_sam_queued_click_and_crash_logs(self):
        import invisibility_cloak.logging_utils as cloak_logs
        import invisibility_cloak.ui as cloak_ui
        with tempfile.TemporaryDirectory() as tmp:
            log_dir = Path(tmp) / "logs"
            try:
                raise ValueError("sam test error")
            except ValueError as exc:
                crash_path = cloak_logs.write_crash_report("unit-test", exc, log_dir=log_dir)
            self.assertTrue(crash_path.exists())
            text = crash_path.read_text(encoding="utf-8")
            self.assertIn("ValueError: sam test error", text)
            self.assertIn("unit-test", text)

            ctrl = cloak_ui.StudioController(
                app, config_path=Path(tmp) / "cfg.json", log_dir=log_dir
            )
            ctrl.detection_mode = "ML: Click Any Cloth (SAM 2)"
            frame = np.zeros((60, 80, 3), np.uint8)

            class FakeSAM:
                def __init__(self):
                    self.points = []

                def set_point(self, x, y):
                    self.points.append((x, y))

                def segment(self, f):
                    return np.ones(f.shape[:2], np.float32)

            fake_sam = FakeSAM()
            with patch.object(ctrl.ml_registry, "get_or_load", return_value=None):
                ctrl.handle_click(frame, 12, 34, now=1.0)
            self.assertEqual(ctrl._pending_sam_point, (12, 34))

            with patch.object(ctrl.ml_registry, "get_or_load", return_value=fake_sam):
                _out, alpha = ctrl.process_frame(frame, now=2.0)
            self.assertEqual(fake_sam.points, [(12, 34)])
            self.assertIsNone(ctrl._pending_sam_point)
            self.assertEqual(alpha.shape, (60, 80))

            import invisibility_cloak.ml as ml
            sync_reg = ml.MLRegistry(retry_cooldown=0.0, log_dir=log_dir)
            self.assertIsNone(
                sync_reg.get_or_load(
                    "bad",
                    lambda _d: (_ for _ in ()).throw(RuntimeError("sync fail")),
                    "Bad",
                )
            )
            self.assertIn("sync fail", sync_reg.get_error("bad") or "")
            loaded_bad = sync_reg.get_or_load("bad", lambda d: {"d": d}, "Bad")
            self.assertEqual(loaded_bad["d"], sync_reg.device)
            ctrl.close()


class RefactorAndEdgeCaseTests(unittest.TestCase):
    def test_enum_config_serialization_and_cli_color_override(self):
        import invisibility_cloak.cli as cli
        import invisibility_cloak.config as cfg
        import invisibility_cloak.ui as cloak_ui

        self.assertEqual(
            cfg.DetectionMode.parse("Color: Green Screen"),
            cfg.DetectionMode.COLOR_GREEN,
        )
        self.assertEqual(cfg.DetectionMode.parse("color_blue"), cfg.DetectionMode.COLOR_BLUE)
        self.assertEqual(cfg.EffectMode.parse("edge glow"), cfg.EffectMode.EDGE_GLOW)
        with self.assertRaises(ValueError):
            cfg.DetectionMode.parse("does_not_exist")

        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "cfg.json"
            cfg.save_config(
                cfg_path,
                {"color_key": app.PRESETS["green"], "min_sat": 115, "min_val": 42},
            )

            # Without explicit --color, saved green config wins.
            args_default = cli.parse_args([])
            ctrl_saved = cloak_ui.StudioController(
                app,
                args=args_default,
                config_path=cfg_path,
                log_dir=Path(tmp) / "logs",
            )
            self.assertEqual(ctrl_saved.detection_mode, "Color: Green Screen")
            self.assertEqual(ctrl_saved.min_sat, 115)

            # With explicit --color blue, CLI overrides saved green config.
            args_blue = cli.parse_args(["--color", "blue", "--shadow-boost"])
            ctrl_cli = cloak_ui.StudioController(
                app,
                args=args_blue,
                config_path=cfg_path,
                log_dir=Path(tmp) / "logs",
            )
            self.assertEqual(ctrl_cli.detection_mode, "Color: Blue Screen")
            self.assertEqual(ctrl_cli.color_key.name, "blue")
            self.assertTrue(ctrl_cli.shadow_boost)

    def test_alpha_smoother_preserves_float32_and_empty_composite_fast_path(self):
        smoother = app.AlphaSmoother(blend=0.65)
        a1 = np.ones((8, 8), dtype=np.float32)
        a2 = np.full((8, 8), 0.25, dtype=np.float32)
        out1 = smoother.update(a1)
        out2 = smoother.update(a2)
        self.assertEqual(out1.dtype, np.float32)
        self.assertEqual(out2.dtype, np.float32)

        frame = np.full((8, 8, 3), 42, dtype=np.uint8)
        bg = np.full((8, 8, 3), 200, dtype=np.uint8)
        comp = app.composite(frame, bg, np.zeros((8, 8), dtype=np.float32))
        np.testing.assert_array_equal(comp, frame)

    def test_mask_refinement_order_and_nonblocking_controller(self):
        import threading
        import time

        import invisibility_cloak.ui as cloak_ui

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ctrl = cloak_ui.StudioController(
                app,
                config_path=tmp_path / "cfg.json",
                export_dir=tmp_path / "exports",
                log_dir=tmp_path / "logs",
            )
            bg = np.full((80, 80, 3), (80, 80, 80), dtype=np.uint8)
            ctrl.capture.background = bg
            frame = bg.copy()
            # Larger static red region matching background
            # (should be removed by bg_diff_gate BEFORE single_cloak)
            bg[5:45, 5:45] = (0, 0, 220)
            frame[5:45, 5:45] = (0, 0, 220)
            # Smaller moving red cloak that differs from background
            frame[55:75, 55:75] = (0, 0, 220)

            ctrl.single_cloak = True
            ctrl.bg_diff_gate = True
            ctrl.use_smooth = False
            _, alpha = ctrl.process_frame(frame, now=1.0)
            self.assertEqual(float(alpha[20, 20]), 0.0)
            self.assertGreater(float(alpha[65, 65]), 0.9)

            # Unique snapshot paths in exports/
            p1 = ctrl.save_snapshot(frame, now=1.0)
            p2 = ctrl.save_snapshot(frame, now=1.0)
            self.assertIsNotNone(p1)
            self.assertIsNotNone(p2)
            self.assertNotEqual(p1, p2)
            self.assertEqual(p1.parent, tmp_path / "exports")

            # Lock-free frame processing: slow ML load does not block UI setters/snapshots
            entered = threading.Event()
            release = threading.Event()

            class SlowSeg:
                def segment(self, f):
                    entered.set()
                    release.wait(timeout=2.0)
                    return np.zeros(f.shape[:2], dtype=np.float32)

            ctrl.set_detection_mode("ML: Person Removal (MediaPipe)")
            with patch.object(ctrl.ml_registry, "get_or_load", return_value=SlowSeg()):
                t = threading.Thread(target=lambda: ctrl.process_frame(frame, now=2.0))
                t.start()
                self.assertTrue(entered.wait(timeout=1.0))
                t0 = time.perf_counter()
                ctrl.set_effect_mode("Predator Shimmer")
                snap = ctrl.get_status_snapshot()
                elapsed = time.perf_counter() - t0
                release.set()
                t.join(timeout=2.0)
            self.assertLess(elapsed, 0.25)
            self.assertEqual(snap["effect_mode"], "Predator Shimmer")
            ctrl.close()

    def test_studio_app_map_canvas_to_frame_split_and_letterbox(self):
        import invisibility_cloak.ui.app as app_mod

        class FakeCanvas:
            def winfo_width(self):
                return 200

            def winfo_height(self):
                return 100

        fake_app = object.__new__(app_mod.StudioApp)
        fake_app.canvas = FakeCanvas()
        fake_app.display_state = {"render_w": 160, "render_h": 80, "split": True}
        # Letterbox offsets: x_off = 20, y_off = 10; eff_w = 80
        self.assertIsNone(fake_app._map_canvas_to_frame(5, 50, (120, 160, 3)))
        self.assertEqual(fake_app._map_canvas_to_frame(20, 10, (120, 160, 3)), (0, 0))
        # Right half of split view maps back into [0..rw)
        self.assertEqual(fake_app._map_canvas_to_frame(140, 50, (120, 160, 3)), (80, 60))

    def test_ml_wrappers_portal_loop_and_recorder_context(self):
        import logging
        import types

        import invisibility_cloak.effects as fx
        import invisibility_cloak.logging_utils as logs
        import invisibility_cloak.ml as ml

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            # logging_utils rebinding & uninstall_crash_hooks
            l1 = logs.setup_logging(tmp_path / "l1")
            l1.info("msg1")
            l2 = logs.setup_logging(tmp_path / "l2")
            l2.info("msg2")
            logs.install_crash_hooks(tmp_path / "l2")
            logs.uninstall_crash_hooks()
            self.assertTrue((tmp_path / "l1" / "cloak.log").exists())
            self.assertTrue((tmp_path / "l2" / "cloak.log").exists())
            # Close handler so TemporaryDirectory can clean up on Windows
            for h in list(l2.handlers):
                l2.removeHandler(h)
                h.close()

            # PacedVideoRecorder fallback logging + context manager
            with patch.object(fx, "_FfmpegWriter", side_effect=RuntimeError("no ffmpeg")), \
                 patch.object(cv2, "VideoWriter") as vw:
                vw.return_value.isOpened.return_value = True
                with (
                    self.assertLogs("cloak.effects", level=logging.WARNING),
                    fx.PacedVideoRecorder(tmp_path / "ctx.mp4", 64, 48, fps=30.0) as rec,
                ):
                    rec.write(np.zeros((48, 64, 3), dtype=np.uint8), now=0.0)
                    # Triggers stall cap
                    rec.write(np.zeros((48, 64, 3), dtype=np.uint8), now=2.0)
                vw.return_value.release.assert_called_once()

            # PortalSource video wraparound
            vid_path = tmp_path / "loop.avi"
            fourcc = cv2.VideoWriter_fourcc(*"MJPG")
            vw_real = cv2.VideoWriter(str(vid_path), fourcc, 10.0, (32, 24))
            vw_real.write(np.full((24, 32, 3), (10, 20, 30), dtype=np.uint8))
            vw_real.release()
            with fx.PortalSource(vid_path) as portal:
                f1 = portal.read_frame(32, 24)
                f2 = portal.read_frame(32, 24)
                self.assertEqual(f1.shape, (24, 32, 3))
                self.assertEqual(f2.shape, (24, 32, 3))

        # LamaInpainter returns frame when < 16 foreground pixels
        lama = object.__new__(ml.LamaInpainter)
        lama._cached_bg = np.full((20, 20, 3), 99, dtype=np.uint8)
        lama._last_mask = None
        lama._frame_counter = 0
        raw_frame = np.full((20, 20, 3), 12, dtype=np.uint8)
        out_lama = lama.inpaint(raw_frame, np.zeros((20, 20), dtype=np.float32))
        np.testing.assert_array_equal(out_lama, raw_frame)

        # TextPromptSegmenter GrabCut fallback
        class FakeBoxes:
            xyxy = type(
                "T",
                (),
                {
                    "detach": lambda self: self,
                    "cpu": lambda self: self,
                    "numpy": lambda self: np.array([[2.0, 2.0, 30.0, 30.0]]),
                },
            )()

            def __len__(self):
                return 1

        class FakeYOLO:
            def __init__(self, _n):
                pass

            def to(self, _d):
                return self

            def set_classes(self, _c):
                pass

            def predict(self, _f, **_kw):
                return [types.SimpleNamespace(boxes=FakeBoxes(), masks=None)]

        with patch.dict("sys.modules", {"ultralytics": types.SimpleNamespace(YOLOWorld=FakeYOLO)}):
            tp = ml.TextPromptSegmenter(device="cpu")
            seg = tp.segment(np.full((40, 40, 3), 100, dtype=np.uint8))
            self.assertEqual(seg.shape, (40, 40))

        # Key-aware spill suppression leaves unrelated hues intact
        blue_band = np.full((20, 20, 3), (255, 0, 0), dtype=np.uint8)
        band_alpha = np.full((20, 20), 0.5, dtype=np.float32)
        untouched = fx.suppress_spill(blue_band, band_alpha, key=app.PRESETS["red"])
        np.testing.assert_array_equal(untouched, blue_band)

    def test_alpha_smoother_concurrent_reset_and_no_bg_copy(self):
        import threading

        import invisibility_cloak.ui as cloak_ui

        smoother = app.AlphaSmoother(blend=0.65)
        a = np.ones((16, 16), dtype=np.float32)
        errors: list[Exception] = []
        stop = threading.Event()

        def updater():
            try:
                while not stop.is_set():
                    out = smoother.update(a)
                    self.assertEqual(out.dtype, np.float32)
            except Exception as exc:
                errors.append(exc)

        t = threading.Thread(target=updater)
        t.start()
        for _ in range(200):
            smoother.reset()
        stop.set()
        t.join(timeout=2.0)
        self.assertEqual(errors, [])

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ctrl = cloak_ui.StudioController(
                app,
                config_path=tmp_path / "cfg.json",
                export_dir=tmp_path / "exports",
                log_dir=tmp_path / "logs",
            )
            frame = np.full((20, 20, 3), (40, 50, 60), dtype=np.uint8)
            out, _ = ctrl.process_frame(frame, now=1.0)
            np.testing.assert_array_equal(out, frame)
            self.assertIsNot(out, frame)
            ctrl.close()


if __name__ == "__main__":
    unittest.main()
