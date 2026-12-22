import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np

import hbb2obb.converter as converter
import hbb2obb.formats as formats
from hbb2obb.converter import (
    ConversionStats,
    aggregate_masks_by_majority_vote,
    clear_model_cache,
    create_obb_annotations_multi_model,
    load_sam_model,
    masks_to_obbs,
    pack_results,
    resolve_confidences,
    save_confidence_annotations,
    save_obb_annotations,
    save_polygon_annotations,
    scale_bounding_boxes,
    unpack_results,
)
from hbb2obb.evaluator import is_edge_box, parse_obb_file


class MockAnnotations:
    """Mock Annotations class for testing"""

    def __init__(self, hbb_xyxy, img_shape):
        self.hbb_xyxy = hbb_xyxy
        self.img_shape = img_shape


class TestConverter(unittest.TestCase):
    def setUp(self):
        # Create test image dimensions
        self.img_width = 640
        self.img_height = 480

        # Create sample HBB boxes
        self.hbb_boxes = np.array(
            [
                [0, 100, 100, 300, 200],  # [label, x1, y1, x2, y2]
                [1, 400, 300, 500, 400],
            ]
        )

        # Create sample image
        self.img = np.zeros((self.img_height, self.img_width, 3), dtype=np.uint8)

    def test_create_obb_annotations_single_mask_inside_hbb(self):
        """Test create_obb_annotations with a single mask inside the HBB"""
        # Create a mask inside the first HBB
        mask = np.zeros((self.img_height, self.img_width), dtype=bool)
        mask[120:180, 120:280] = True  # Mask smaller than the HBB

        all_models_masks = [[mask]]

        result, masks, contours, confidences = create_obb_annotations_multi_model(
            self.hbb_boxes[0:1], all_models_masks, opening_kernel_percentage=0.0
        )

        self.assertEqual(len(result), 1, "Should return 1 OBB annotation")
        self.assertEqual(result[0][0], 0, "Label should be preserved")
        self.assertEqual(len(result[0]), 9, "OBB should have label + 8 coordinates")

        # The result should be an OBB derived from the mask
        # Since our mask is rectangular and aligned with axes, the OBB should be similar to the mask bounds
        x_coords = result[0][1::2]  # x coordinates are at odd indices
        y_coords = result[0][2::2]  # y coordinates are at even indices

        self.assertTrue(np.min(x_coords) >= 120, "OBB should be inside or match mask boundary")
        self.assertTrue(np.max(x_coords) <= 280, "OBB should be inside or match mask boundary")
        self.assertTrue(np.min(y_coords) >= 120, "OBB should be inside or match mask boundary")
        self.assertTrue(np.max(y_coords) <= 180, "OBB should be inside or match mask boundary")

    def test_create_obb_annotations_mask_larger_than_hbb(self):
        """Test create_obb_annotations with a mask larger than the HBB"""
        # Create a mask larger than the first HBB
        mask = np.zeros((self.img_height, self.img_width), dtype=bool)
        mask[80:220, 80:320] = True  # Mask larger than the HBB

        all_models_masks = [[mask]]

        result, masks, contours, confidences = create_obb_annotations_multi_model(
            self.hbb_boxes[0:1], all_models_masks, opening_kernel_percentage=0.0
        )

        self.assertEqual(len(result), 1, "Should return 1 OBB annotation")

        # The result should be an OBB derived from the mask but constrained by the HBB
        # Verify the OBB is constrained to the HBB
        label, x1, y1, x2, y2, x3, y3, x4, y4 = result[0]
        self.assertEqual(label, 0, "Label should be preserved")

        # Get the bounding rectangle of the resulting OBB
        min_x = min(x1, x2, x3, x4)
        max_x = max(x1, x2, x3, x4)
        min_y = min(y1, y2, y3, y4)
        max_y = max(y1, y2, y3, y4)

        # The mask is cropped to the HBB, so the OBB should not exceed the HBB
        self.assertTrue(min_x >= self.hbb_boxes[0, 1], "OBB should not exceed HBB boundary")
        self.assertTrue(min_y >= self.hbb_boxes[0, 2], "OBB should not exceed HBB boundary")
        self.assertTrue(max_x <= self.hbb_boxes[0, 3], "OBB should not exceed HBB boundary")
        self.assertTrue(max_y <= self.hbb_boxes[0, 4], "OBB should not exceed HBB boundary")

    def test_create_obb_annotations_multiple_models(self):
        """Test create_obb_annotations with multiple models' masks"""
        # Create masks from different models
        mask1 = np.zeros((self.img_height, self.img_width), dtype=bool)
        mask1[120:180, 120:280] = True

        mask2 = np.zeros((self.img_height, self.img_width), dtype=bool)
        mask2[110:190, 110:290] = True

        all_models_masks = [[mask1], [mask2]]

        result, masks, contours, confidences = create_obb_annotations_multi_model(
            self.hbb_boxes[0:1], all_models_masks, opening_kernel_percentage=0.0
        )

        self.assertEqual(len(result), 1, "Should return 1 OBB annotation")
        self.assertEqual(result[0][0], 0, "Label should be preserved")

    def test_create_obb_annotations_no_valid_masks(self):
        """Test create_obb_annotations with no valid masks"""
        # Create an empty mask
        mask = np.zeros((self.img_height, self.img_width), dtype=bool)
        all_models_masks = [[mask]]

        result, masks, contours, confidences = create_obb_annotations_multi_model(
            self.hbb_boxes[0:1], all_models_masks, opening_kernel_percentage=0.0
        )

        self.assertEqual(len(result), 1, "Should return 1 OBB annotation")
        self.assertEqual(result[0][0], 0, "Label should be preserved")

        # With no valid mask, it should fall back to using the HBB
        expected_box_points = [
            100,
            100,  # x1, y1
            300,
            100,  # x2, y2
            300,
            200,  # x3, y3
            100,
            200,  # x4, y4
        ]

        for i, val in enumerate(expected_box_points):
            self.assertEqual(result[0][i + 1], val, f"OBB coordinate {i + 1} should match HBB")

    def test_a_fallback_is_the_hbb_as_read_not_the_scaled_prompt(self):
        """The prompt is enlarged by the scale factor; a box with no mask falls back to the original."""
        mask = np.zeros((self.img_height, self.img_width), dtype=bool)
        prompts = np.array([[0, 90.0, 95.0, 310.0, 205.0]])
        original = np.array([[0, 100.4, 99.6, 299.5, 200.2]])

        result, _, contours, confidences = create_obb_annotations_multi_model(
            prompts, [[mask]], opening_kernel_percentage=0.0, fallback_boxes=original
        )

        self.assertEqual(list(result[0]), [0, 100, 100, 300, 100, 300, 200, 100, 200])
        self.assertIsNone(contours[0])
        self.assertEqual(confidences[0], 0.0)

    def test_create_obb_annotations_non_rectangular_mask(self):
        """Test create_obb_annotations with a non-rectangular mask"""
        # Create a triangular mask
        mask = np.zeros((self.img_height, self.img_width), dtype=bool)
        for i in range(100, 200):
            width = int((i - 100) * 2)
            start = 100 + (200 - width) // 2
            mask[i, start : start + width] = True

        all_models_masks = [[mask]]

        result, masks, contours, confidences = create_obb_annotations_multi_model(
            self.hbb_boxes[0:1], all_models_masks, opening_kernel_percentage=0.0
        )

        self.assertEqual(len(result), 1, "Should return 1 OBB annotation")
        self.assertEqual(result[0][0], 0, "Label should be preserved")

        # For a triangular mask, the OBB should be oriented

    def test_aggregate_masks_by_majority_vote_single_mask(self):
        """Test aggregating a single mask"""
        mask = np.zeros((100, 100), dtype=bool)
        mask[25:75, 25:75] = True

        result = aggregate_masks_by_majority_vote([mask])

        # Result should be identical to the input mask
        np.testing.assert_array_equal(result, mask)

    def test_aggregate_masks_by_majority_vote_identical_masks(self):
        """Test aggregating multiple identical masks"""
        mask = np.zeros((100, 100), dtype=bool)
        mask[25:75, 25:75] = True

        result = aggregate_masks_by_majority_vote([mask, mask, mask])

        # Result should be identical to any of the input masks
        np.testing.assert_array_equal(result, mask)

    def test_aggregate_masks_by_majority_vote_different_masks(self):
        """Test majority voting with different masks"""
        base_mask = np.zeros((100, 100), dtype=bool)

        mask1 = base_mask.copy()
        mask1[20:60, 20:60] = True

        mask2 = base_mask.copy()
        mask2[25:65, 25:65] = True

        mask3 = base_mask.copy()
        mask3[30:70, 30:70] = True

        result = aggregate_masks_by_majority_vote([mask1, mask2, mask3])

        # Check that pixels voted by majority (2/3) are included
        self.assertTrue(result[30, 30], "Pixel voted by majority should be True")
        self.assertTrue(result[55, 55], "Pixel voted by majority should be True")

        # Check that pixels voted by minority (1/3) are excluded
        self.assertFalse(result[20, 20], "Pixel voted by minority should be False")
        self.assertFalse(result[65, 65], "Pixel voted by minority should be False")

    def test_scale_boxes_single_factor(self):
        """Test scale boxes with a single factor"""
        factor = 0.1
        annotations = MockAnnotations(self.hbb_boxes, (self.img_width, self.img_height))

        result = scale_bounding_boxes(annotations, factor)

        # Check dimensions of result
        self.assertEqual(result.shape, self.hbb_boxes.shape)

        # First box: [0, 100, 100, 300, 200]
        orig_width = self.hbb_boxes[0, 3] - self.hbb_boxes[0, 1]  # 200
        orig_height = self.hbb_boxes[0, 4] - self.hbb_boxes[0, 2]  # 100

        expected_x1 = max(0, self.hbb_boxes[0, 1] - orig_width * factor)  # 100 - 200*0.1 = 80
        expected_y1 = max(0, self.hbb_boxes[0, 2] - orig_height * factor)  # 100 - 100*0.1 = 90
        expected_x2 = min(self.img_width - 1, self.hbb_boxes[0, 3] + orig_width * factor)  # 300 + 200*0.1 = 320
        expected_y2 = min(self.img_height - 1, self.hbb_boxes[0, 4] + orig_height * factor)  # 200 + 100*0.1 = 210

        self.assertAlmostEqual(result[0, 1], expected_x1, delta=1)
        self.assertAlmostEqual(result[0, 2], expected_y1, delta=1)
        self.assertAlmostEqual(result[0, 3], expected_x2, delta=1)
        self.assertAlmostEqual(result[0, 4], expected_y2, delta=1)

    def test_scale_boxes_dual_factors(self):
        """Test scale boxes with different factors for short and long sides"""
        factors = (0.05, 0.15)  # (short_factor, long_factor)
        annotations = MockAnnotations(self.hbb_boxes, (self.img_width, self.img_height))

        result = scale_bounding_boxes(annotations, factors)

        # For the first box (wider than tall), width is the long dimension
        orig_width = self.hbb_boxes[0, 3] - self.hbb_boxes[0, 1]  # 200
        orig_height = self.hbb_boxes[0, 4] - self.hbb_boxes[0, 2]  # 100

        # Apply the appropriate factors
        expected_x1 = max(0, self.hbb_boxes[0, 1] - orig_width * factors[1])  # long factor for width
        expected_y1 = max(0, self.hbb_boxes[0, 2] - orig_height * factors[0])  # short factor for height
        expected_x2 = min(self.img_width - 1, self.hbb_boxes[0, 3] + orig_width * factors[1])
        expected_y2 = min(self.img_height - 1, self.hbb_boxes[0, 4] + orig_height * factors[0])

        self.assertAlmostEqual(result[0, 1], expected_x1, delta=1)
        self.assertAlmostEqual(result[0, 2], expected_y1, delta=1)
        self.assertAlmostEqual(result[0, 3], expected_x2, delta=1)
        self.assertAlmostEqual(result[0, 4], expected_y2, delta=1)

    def test_scale_boxes_boundary_constraints(self):
        """Test that scaled boxes don't exceed image boundaries"""
        factor = 0.2
        # Create a box near the boundary
        boundary_box = np.array([[0, 5, 5, 20, 15]])  # Very close to left and top edges

        annotations = MockAnnotations(boundary_box, (self.img_width, self.img_height))
        result = scale_bounding_boxes(annotations, factor)

        # Check that we don't go below 0
        self.assertGreaterEqual(result[0, 1], 0)
        self.assertGreaterEqual(result[0, 2], 0)

        # Create a box near the right and bottom boundary
        boundary_box = np.array(
            [[0, self.img_width - 20, self.img_height - 15, self.img_width - 5, self.img_height - 5]]
        )

        annotations = MockAnnotations(boundary_box, (self.img_width, self.img_height))
        result = scale_bounding_boxes(annotations, factor)

        # Check that we don't exceed image dimensions
        self.assertLessEqual(result[0, 3], self.img_width - 1)
        self.assertLessEqual(result[0, 4], self.img_height - 1)


class TestModelCache(unittest.TestCase):
    """Tests for the SAM/FastSAM model cache (load-once behavior)."""

    def setUp(self):
        # Count constructor calls and stub out the real ultralytics models
        self.sam_calls = []
        self.fastsam_calls = []

        def fake_sam(path):
            self.sam_calls.append(str(path))
            return ("SAM", str(path))

        def fake_fastsam(path):
            self.fastsam_calls.append(str(path))
            return ("FastSAM", str(path))

        self._orig_sam = converter.SAM
        self._orig_fastsam = converter.FastSAM
        converter.SAM = fake_sam
        converter.FastSAM = fake_fastsam
        clear_model_cache()

    def tearDown(self):
        converter.SAM = self._orig_sam
        converter.FastSAM = self._orig_fastsam
        clear_model_cache()

    def test_model_loaded_once_and_reused(self):
        first = load_sam_model("sam_b")
        second = load_sam_model("sam_b")
        # Same instance returned, constructor called only once
        self.assertIs(first, second)
        self.assertEqual(len(self.sam_calls), 1)

    def test_name_and_pt_suffix_share_cache_entry(self):
        load_sam_model("sam_b")
        load_sam_model("sam_b.pt")  # resolves to the same weights path
        self.assertEqual(len(self.sam_calls), 1)

    def test_fastsam_routed_to_fastsam_loader(self):
        load_sam_model("FastSAM-s")
        self.assertEqual(len(self.fastsam_calls), 1)
        self.assertEqual(len(self.sam_calls), 0)

    def test_clear_model_cache_forces_reload(self):
        load_sam_model("sam_b")
        clear_model_cache()
        load_sam_model("sam_b")
        self.assertEqual(len(self.sam_calls), 2)

    def test_checkpoints_load_from_the_models_directory_given(self):
        load_sam_model("sam_b", models_dir=Path("/weights"))
        self.assertEqual(self.sam_calls, [str(Path("/weights") / "sam_b.pt")])

    def test_sam31_is_refused_on_an_ultralytics_that_loads_it_with_random_weights(self):
        for name in ("sam3.1_multiplex", "sam3.1_multiplex.pt"):
            with mock.patch("ultralytics.__version__", "8.4.147"), self.assertRaisesRegex(RuntimeError, "8.4.148"):
                load_sam_model(name)
        self.assertEqual(self.sam_calls, [])

    def test_sam31_loads_from_the_first_ultralytics_that_supports_it(self):
        with mock.patch("ultralytics.__version__", "8.4.148"):
            load_sam_model("sam3.1_multiplex", models_dir=Path("/weights"))
        self.assertEqual(self.sam_calls, [str(Path("/weights") / "sam3.1_multiplex.pt")])

    def test_the_sam31_floor_does_not_apply_to_other_models(self):
        with mock.patch("ultralytics.__version__", "8.3.237"):
            load_sam_model("sam3")
            load_sam_model("sam_b")
        self.assertEqual(len(self.sam_calls), 2)


class TestConfidence(unittest.TestCase):
    """Tests for the per-OBB confidence score."""

    def setUp(self):
        self.img_width = 640
        self.img_height = 480
        # Single HBB covering the region the test masks live in
        self.hbb_boxes = np.array([[0, 100, 100, 300, 200]])

    def test_rectangular_mask_high_confidence(self):
        """A well-aligned rectangular mask fills its min-area rect -> confidence ~1.0."""
        mask = np.zeros((self.img_height, self.img_width), dtype=bool)
        mask[120:180, 120:280] = True
        _, _, _, confidences = create_obb_annotations_multi_model(
            [self.hbb_boxes[0]], [[mask]], opening_kernel_percentage=0.0
        )

        self.assertEqual(len(confidences), 1)
        self.assertGreater(confidences[0], 0.95, "Rectangular mask should score near 1.0")
        self.assertLessEqual(confidences[0], 1.0)

    def test_fallback_zero_confidence(self):
        """No usable mask -> HBB fallback with confidence 0.0."""
        mask = np.zeros((self.img_height, self.img_width), dtype=bool)
        _, _, _, confidences = create_obb_annotations_multi_model(
            [self.hbb_boxes[0]], [[mask]], opening_kernel_percentage=0.0
        )

        self.assertEqual(confidences, [0.0])

    def test_disagreeing_models_lower_consensus(self):
        """Two disagreeing masks yield lower confidence than two identical masks."""
        mask_a = np.zeros((self.img_height, self.img_width), dtype=bool)
        mask_a[120:180, 120:280] = True
        mask_b = np.zeros((self.img_height, self.img_width), dtype=bool)
        mask_b[130:170, 150:250] = True  # overlaps but differs from mask_a

        _, _, _, conf_agree = create_obb_annotations_multi_model(
            [self.hbb_boxes[0]], [[mask_a], [mask_a]], opening_kernel_percentage=0.0
        )
        _, _, _, conf_disagree = create_obb_annotations_multi_model(
            [self.hbb_boxes[0]], [[mask_a], [mask_b]], opening_kernel_percentage=0.0
        )

        self.assertLess(conf_disagree[0], conf_agree[0], "Disagreeing models should lower confidence")

    def test_all_confidences_within_unit_range(self):
        """Confidence scores are always within [0, 1]."""
        mask = np.zeros((self.img_height, self.img_width), dtype=bool)
        mask[120:180, 120:280] = True
        empty = np.zeros((self.img_height, self.img_width), dtype=bool)
        boxes = np.array([[0, 100, 100, 300, 200], [1, 400, 300, 500, 400]])
        _, _, _, confidences = create_obb_annotations_multi_model(boxes, [[mask, empty]], opening_kernel_percentage=0.0)

        self.assertEqual(len(confidences), 2)
        for c in confidences:
            self.assertGreaterEqual(c, 0.0)
            self.assertLessEqual(c, 1.0)


class TestSaveConfidenceRoundTrip(unittest.TestCase):
    """save_obb_annotations with confidences -> parse_obb_file still reads the boxes."""

    def test_confidence_column_written_and_parsed(self):
        obb_annotations = np.array([[0, 100, 100, 300, 100, 300, 200, 100, 200]])
        confidences = [0.7321]

        with tempfile.TemporaryDirectory() as tmp:
            obb_dir = Path(tmp)
            img_path = obb_dir / "sample.jpg"
            save_obb_annotations(obb_annotations, obb_dir, img_path, confidences=confidences)

            saved = obb_dir / "sample.txt"
            parts = saved.read_text().strip().split()
            self.assertEqual(len(parts), 10, "Line should have label + 8 coords + confidence")
            self.assertAlmostEqual(float(parts[9]), 0.7321, places=4)

            # The evaluator's parser tolerates (and ignores) the 10th column
            boxes = parse_obb_file(saved)
            self.assertEqual(len(boxes), 1, "Parser must not skip the 10-field line")
            self.assertEqual(boxes[0]["label"], 0)


class TestPackUnpackResults(unittest.TestCase):
    """unpack_results() must invert pack_results() for every combination of the three flags,
    exactly as the CLI relies on, without either side hard-coding the other's append order."""

    def setUp(self):
        self.obb_annotations = np.array([[0, 100, 100, 300, 100, 300, 200, 100, 200]])
        self.confidences = [0.5]
        self.contours = [np.array([[100, 100]])]
        self.stats = ConversionStats(boxes=1, fallbacks=0)

    def _round_trip(self, return_confidence, return_contours, return_stats=False):
        packed = pack_results(
            self.obb_annotations,
            self.confidences,
            self.contours,
            self.stats,
            return_confidence,
            return_contours,
            return_stats,
        )
        return unpack_results(packed, return_confidence, return_contours, return_stats)

    def test_neither_flag(self):
        obb, confidences, contours, stats = self._round_trip(False, False)
        np.testing.assert_array_equal(obb, self.obb_annotations)
        self.assertIsNone(confidences)
        self.assertIsNone(contours)
        self.assertIsNone(stats)

    def test_confidence_only(self):
        obb, confidences, contours, stats = self._round_trip(True, False)
        np.testing.assert_array_equal(obb, self.obb_annotations)
        self.assertEqual(confidences, self.confidences)
        self.assertIsNone(contours)
        self.assertIsNone(stats)

    def test_contours_only(self):
        obb, confidences, contours, stats = self._round_trip(False, True)
        np.testing.assert_array_equal(obb, self.obb_annotations)
        self.assertIsNone(confidences)
        self.assertEqual(contours, self.contours)
        self.assertIsNone(stats)

    def test_both_flags(self):
        obb, confidences, contours, stats = self._round_trip(True, True)
        np.testing.assert_array_equal(obb, self.obb_annotations)
        self.assertEqual(confidences, self.confidences)
        self.assertEqual(contours, self.contours)
        self.assertIsNone(stats)

    def test_stats_only(self):
        obb, confidences, contours, stats = self._round_trip(False, False, True)
        np.testing.assert_array_equal(obb, self.obb_annotations)
        self.assertIsNone(confidences)
        self.assertIsNone(contours)
        self.assertEqual(stats, self.stats)

    def test_every_flag(self):
        obb, confidences, contours, stats = self._round_trip(True, True, True)
        np.testing.assert_array_equal(obb, self.obb_annotations)
        self.assertEqual(confidences, self.confidences)
        self.assertEqual(contours, self.contours)
        self.assertEqual(stats, self.stats)

    def test_the_stats_extra_comes_last(self):
        """The append order is the contract; a caller reading the tuple by index depends on it."""
        packed = pack_results(self.obb_annotations, self.confidences, self.contours, self.stats, True, True, True)
        self.assertIs(packed[-1], self.stats)


class TestMaskRetention(unittest.TestCase):
    """
    Only the visualization reads the aggregated masks, and each one is a full frame of bool.

    A frame of 76 objects at 3840x2160 is over half a gigabyte of array that a run without
    --save_img never looks at, held until the frame is finished. Mostly-False pages compress
    almost perfectly, so the machine goes into memory compression while the process's own RSS
    stays small, which is what the reported slowdown looked like from outside.
    """

    def setUp(self):
        self.hbb_boxes = np.array([[0, 100, 100, 300, 200], [1, 400, 300, 500, 400]])
        mask = np.zeros((480, 640), dtype=bool)
        mask[120:180, 120:280] = True
        self.masks = [[mask]]

    def _masks_for(self, **kwargs):
        return create_obb_annotations_multi_model(
            self.hbb_boxes[0:1], self.masks, opening_kernel_percentage=0.0, **kwargs
        )[1]

    def test_the_default_keeps_them(self):
        """What every direct caller and every shipped visualization has always got."""
        kept = self._masks_for()
        self.assertEqual(len(kept), 1)
        self.assertIsInstance(kept[0], np.ndarray)

    def test_a_caller_that_will_not_draw_them_gets_none_in_their_place(self):
        dropped = self._masks_for(keep_masks=False)
        self.assertEqual(dropped, [None], "the list stays row-aligned with the boxes")

    def test_the_annotations_are_the_same_either_way(self):
        args = (self.hbb_boxes[0:1], self.masks)
        with_masks = create_obb_annotations_multi_model(*args, opening_kernel_percentage=0.0)
        without = create_obb_annotations_multi_model(*args, opening_kernel_percentage=0.0, keep_masks=False)
        np.testing.assert_array_equal(with_masks[0], without[0])
        self.assertEqual(with_masks[3], without[3])

    def test_the_prompt_masks_are_never_written_through(self):
        """
        The overlap search references the best mask rather than copying it, which is only safe
        while nothing downstream mutates it.
        """
        before = self.masks[0][0].copy()
        create_obb_annotations_multi_model(self.hbb_boxes[0:1], self.masks, opening_kernel_percentage=0.3)
        np.testing.assert_array_equal(self.masks[0][0], before)


class TestTrimDeviceCache(unittest.TestCase):
    """The per-frame allocator trim is Metal's alone; CUDA keeps the between-run clear it had."""

    def setUp(self):
        import torch

        self.torch = torch
        self.calls = []
        self._orig = torch.mps.empty_cache
        torch.mps.empty_cache = lambda: self.calls.append(1)

    def tearDown(self):
        self.torch.mps.empty_cache = self._orig

    def test_a_metal_device_is_trimmed(self):
        converter.trim_device_cache(SimpleNamespace(type="mps"))
        self.assertEqual(len(self.calls), 1)

    def test_a_cuda_device_is_not(self):
        converter.trim_device_cache(SimpleNamespace(type="cuda"))
        self.assertEqual(self.calls, [])

    def test_no_device_at_all_is_not_an_error(self):
        converter.trim_device_cache(None)
        self.assertEqual(self.calls, [])


class TestConversionStats(unittest.TestCase):
    """The share is what the CLI thresholds on, so a frame with no boxes must not divide by zero."""

    def test_share_of_a_mixed_frame(self):
        self.assertAlmostEqual(ConversionStats(boxes=4, fallbacks=1).share, 0.25)

    def test_a_frame_with_no_boxes_has_no_share(self):
        self.assertEqual(ConversionStats(boxes=0, fallbacks=0).share, 0.0)

    def test_a_frame_that_fell_back_entirely(self):
        self.assertEqual(ConversionStats(boxes=7, fallbacks=7).share, 1.0)


class TestResolveConfidences(unittest.TestCase):
    """Tests for picking which confidence score gets reported."""

    def setUp(self):
        self.conversion = [0.9, 0.5]
        self.detector = np.array([0.8, 0.4])

    def test_conversion_source_is_unchanged(self):
        """The default leaves the heuristic conversion scores untouched."""
        result = resolve_confidences(self.conversion, self.detector, "conversion")
        self.assertEqual(result, self.conversion)

    def test_detector_source(self):
        """'detector' reports the score parsed from the HBB input file."""
        result = resolve_confidences(self.conversion, self.detector, "detector")
        np.testing.assert_allclose(result, [0.8, 0.4])

    def test_combined_source(self):
        """'combined' multiplies the detector and conversion scores."""
        result = resolve_confidences(self.conversion, self.detector, "combined")
        np.testing.assert_allclose(result, [0.72, 0.2])

    def test_missing_detector_score_falls_back(self):
        """A nan detector score (no confidence column) falls back to the conversion score."""
        detector = np.array([0.8, float("nan")])

        np.testing.assert_allclose(resolve_confidences(self.conversion, detector, "detector"), [0.8, 0.5])
        np.testing.assert_allclose(resolve_confidences(self.conversion, detector, "combined"), [0.72, 0.5])

    def test_no_detector_scores_at_all(self):
        """With no scores available, every box falls back and nothing is nan."""
        detector = np.array([float("nan"), float("nan")])
        result = resolve_confidences(self.conversion, detector, "detector")

        np.testing.assert_allclose(result, self.conversion)
        self.assertFalse(np.isnan(result).any())

    def test_empty_input(self):
        """Empty input yields an empty result for every source."""
        for source in ("conversion", "detector", "combined"):
            self.assertEqual(list(resolve_confidences([], np.empty((0,)), source)), [])

    def test_unsupported_source_raises(self):
        """An unknown confidence source is rejected rather than silently ignored."""
        with self.assertRaises(ValueError):
            resolve_confidences(self.conversion, self.detector, "detector_only")

    def test_length_mismatch_raises(self):
        """A detector_scores/conversion_scores length mismatch is rejected, not silently masked."""
        with self.assertRaises(ValueError):
            resolve_confidences(self.conversion, np.array([0.8]), "detector")


class TestSavePolygonAnnotations(unittest.TestCase):
    """Tests for writing the segmentation polygons alongside the OBBs."""

    def setUp(self):
        img_height, img_width = 480, 640
        self.hbb_boxes = np.array(
            [
                [0, 100, 100, 300, 200],  # [label, x1, y1, x2, y2]
                [1, 400, 300, 500, 400],
            ]
        )

        # A rotated ellipse inside the first HBB only, so the second object falls back to its HBB
        mask = np.zeros((img_height, img_width), dtype=np.uint8)
        cv2.ellipse(mask, (200, 150), (80, 40), 20, 0, 360, 1, -1)

        self.obb_annotations, _, self.contours, self.confidences = create_obb_annotations_multi_model(
            self.hbb_boxes, [[mask.astype(bool)]], opening_kernel_percentage=0.0
        )

    def write_both(self, tmp, confidences=None, simplify_epsilon=0.0):
        """Write the OBB and polygon files for a fake image and return their lines."""
        img_path = Path(tmp) / "images" / "sample.jpg"
        obb_dir = Path(tmp) / "labels_obb"
        polygon_dir = Path(tmp) / "labels_polygon"

        save_obb_annotations(self.obb_annotations, obb_dir, img_path, confidences=confidences)
        save_polygon_annotations(
            self.contours, self.obb_annotations, polygon_dir, img_path, confidences, simplify_epsilon
        )

        return (
            (obb_dir / "sample.txt").read_text().splitlines(),
            (polygon_dir / "sample.txt").read_text().splitlines(),
        )

    def test_setup_has_one_contour_and_one_fallback(self):
        """The fixture must exercise both the segmented and the fallback path"""
        self.assertIsNotNone(self.contours[0], "First object should have a contour")
        self.assertIsNone(self.contours[1], "Second object should be a fallback")

    def test_fallback_writes_four_point_line(self):
        """A fallback object is written as a four-point rectangle, not skipped"""
        with tempfile.TemporaryDirectory() as tmp:
            obb_lines, polygon_lines = self.write_both(tmp)

        parts = polygon_lines[1].split()
        self.assertEqual(len(parts), 9, "Fallback line should be a label plus four points")
        self.assertEqual(parts[1:], obb_lines[1].split()[1:], "Fallback polygon should equal its OBB row")

    def test_fallback_matches_its_obb_when_normalized(self):
        """
        The fallback reuses the OBB corners, and coordinate_fields is the only place they are
        rounded. Rounding them first in the polygon writer, as an int cast did, would put the
        normalized polygon a pixel off the OBB it is supposed to equal. The pipeline hands both
        writers an integer array today, so this drives them directly with a fractional one.
        """
        img_shape = (640, 480)
        obb = np.array([[0, 400.6, 300.4, 500.6, 300.4, 500.6, 400.4, 400.6, 400.4]])

        with tempfile.TemporaryDirectory() as tmp:
            img_path = Path(tmp) / "images" / "sample.jpg"
            save_obb_annotations(obb, Path(tmp) / "obb", img_path, normalize=True, img_shape=img_shape)
            save_polygon_annotations([None], obb, Path(tmp) / "poly", img_path, normalize=True, img_shape=img_shape)
            obb_line = (Path(tmp) / "obb" / "sample.txt").read_text().split()
            polygon_line = (Path(tmp) / "poly" / "sample.txt").read_text().split()

        self.assertEqual(polygon_line[1:], obb_line[1:])
        self.assertEqual(float(obb_line[1]), 400.6 / 640, "the OBB writer must not pre-round either")

    def test_row_aligned_with_obb_file(self):
        """The polygon file has one line per OBB, in the same order"""
        with tempfile.TemporaryDirectory() as tmp:
            obb_lines, polygon_lines = self.write_both(tmp)

        self.assertEqual(len(polygon_lines), len(obb_lines), "Both files should have the same number of lines")
        self.assertEqual(
            [line.split()[0] for line in polygon_lines],
            [line.split()[0] for line in obb_lines],
            "Class labels should match line by line",
        )

    def test_segmented_object_written_as_polygon(self):
        """A segmented object keeps its full contour, not just four corners"""
        with tempfile.TemporaryDirectory() as tmp:
            _, polygon_lines = self.write_both(tmp)

        parts = polygon_lines[0].split()
        self.assertGreater(len(parts), 9, "A segmented object should have more than four points")
        self.assertEqual((len(parts) - 1) % 2, 0, "Coordinates should come in x y pairs")

    def test_confidence_column_mirrors_obb_file(self):
        """The trailing confidence field is identical in both files"""
        with tempfile.TemporaryDirectory() as tmp:
            obb_lines, polygon_lines = self.write_both(tmp, confidences=self.confidences)

        for polygon_line, obb_line in zip(polygon_lines, obb_lines):
            self.assertEqual(polygon_line.split()[-1], obb_line.split()[-1])
        self.assertEqual(float(polygon_lines[1].split()[-1]), 0.0, "Fallback should keep confidence 0.0")

    def test_simplification_reduces_vertices(self):
        """A positive epsilon drops vertices but never below a triangle"""
        with tempfile.TemporaryDirectory() as tmp:
            _, raw_lines = self.write_both(tmp)
        with tempfile.TemporaryDirectory() as tmp:
            _, simplified_lines = self.write_both(tmp, simplify_epsilon=0.02)

        raw_points = (len(raw_lines[0].split()) - 1) // 2
        simplified_points = (len(simplified_lines[0].split()) - 1) // 2
        self.assertLess(simplified_points, raw_points, "Simplification should drop vertices")
        self.assertGreaterEqual(simplified_points, 3, "Simplification should never leave fewer than 3 points")
        self.assertEqual(len(simplified_lines[1].split()), 9, "Fallback rectangles are never simplified")

    def test_empty_annotations_write_empty_file(self):
        """An image with no objects produces an empty polygon file"""
        with tempfile.TemporaryDirectory() as tmp:
            img_path = Path(tmp) / "images" / "sample.jpg"
            polygon_dir = Path(tmp) / "labels_polygon"
            save_polygon_annotations([], np.array([]), polygon_dir, img_path)

            self.assertEqual((polygon_dir / "sample.txt").read_text(), "")

    def test_contour_count_mismatch_raises(self):
        """Row alignment is enforced, not assumed"""
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                save_polygon_annotations(self.contours[:1], self.obb_annotations, Path(tmp), Path(tmp) / "sample.jpg")


class TestDeviceForwarding(unittest.TestCase):
    """`hbb2obb(device=...)` must reach the ultralytics inference call."""

    class _FakeResult:
        masks = None  # no mask -> the box falls back to its HBB, which is all this test needs

    class _FakeModel:
        def __init__(self):
            self.calls = []

        def __call__(self, _img, **kwargs):
            self.calls.append(kwargs)
            return [TestDeviceForwarding._FakeResult()]

    def setUp(self):
        self.model = self._FakeModel()
        self._orig_loader = converter.load_sam_model
        converter.load_sam_model = lambda _name, **_kwargs: self.model

        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.img_path = root / "images" / "sample.jpg"
        self.img_path.parent.mkdir()
        cv2.imwrite(str(self.img_path), np.zeros((200, 200, 3), np.uint8))
        self.hbb_dir = root / "labels_hbb"
        self.hbb_dir.mkdir()
        (self.hbb_dir / "sample.txt").write_text("0 100 100 40 40\n")

    def tearDown(self):
        converter.load_sam_model = self._orig_loader
        self.tmp.cleanup()

    def _run(self, **kwargs):
        converter.hbb2obb(img_path=self.img_path, hbb_dir=self.hbb_dir, sam_models=["sam_b"], **kwargs)
        return self.model.calls[0]

    def test_device_is_passed_through(self):
        self.assertEqual(self._run(device="cpu")["device"], "cpu")

    def test_no_device_leaves_it_unset(self):
        self.assertNotIn("device", self._run())

    def test_explicit_model_kwargs_device_wins(self):
        self.assertEqual(self._run(device="cpu", model_kwargs={"device": "0"})["device"], "0")

    def test_a_shared_model_kwargs_dict_is_not_mutated(self):
        shared = {}
        self._run(device="cpu", model_kwargs=shared)
        self.assertEqual(shared, {})


class TestNormalizedOutput(unittest.TestCase):
    """
    `--normalize` writes the convention Ultralytics reads, and absolute output is untouched.

    Ultralytics asserts every YOLO coordinate is <= 1.01 and drops the label otherwise, so an
    absolute OBB file is rejected as corrupt and a dataset of them trains on nothing.
    """

    def setUp(self):
        self.obb = np.array([[0, 100, 200, 300, 200, 300, 400, 100, 400]])
        self.contours = [np.array([[[100, 200]], [[300, 200]], [[300, 400]], [[100, 400]]], np.int32)]
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.img_path = self.root / "images" / "f.jpg"

    def tearDown(self):
        self.tmp.cleanup()

    def test_absolute_output_is_unchanged(self):
        """The default is byte for byte what it always was: the shipped sample depends on it"""
        save_obb_annotations(self.obb, self.root / "labels", self.img_path)
        self.assertEqual((self.root / "labels" / "f.txt").read_text().strip(), "0 100 200 300 200 300 400 100 400")

    def test_normalized_coordinates_divide_x_by_width_and_y_by_height(self):
        save_obb_annotations(self.obb, self.root / "labels", self.img_path, normalize=True, img_shape=(3840, 2160))
        values = [float(v) for v in (self.root / "labels" / "f.txt").read_text().split()[1:]]
        self.assertAlmostEqual(values[0], 100 / 3840)
        self.assertAlmostEqual(values[1], 200 / 2160)
        self.assertTrue(all(0.0 <= v <= 1.0 for v in values))

    def test_the_round_trip_recovers_the_pixels_the_derived_formats_round(self):
        """
        Ten decimals keep the error far below the half-hundredth of a pixel that would move a
        DOTA, VOC or COCO integer derived from the same box.
        """
        save_obb_annotations(self.obb, self.root / "labels", self.img_path, normalize=True, img_shape=(3840, 2160))
        recovered = formats.read_yolo(self.root / "labels" / "f.txt", 3840, 2160)[0].quad.reshape(-1)
        self.assertTrue(np.allclose(recovered, self.obb[0][1:], atol=0.005))

    def test_polygons_follow_the_obb_convention(self):
        """One directory must never mix the two conventions"""
        save_polygon_annotations(
            self.contours, self.obb, self.root / "poly", self.img_path, normalize=True, img_shape=(3840, 2160)
        )
        values = [float(v) for v in (self.root / "poly" / "f.txt").read_text().split()[1:]]
        self.assertTrue(all(0.0 <= v <= 1.0 for v in values))

    def test_normalizing_without_a_frame_size_is_refused(self):
        with self.assertRaises(ValueError):
            save_obb_annotations(self.obb, self.root / "labels", self.img_path, normalize=True)


class TestDeviceResultRelease(unittest.TestCase):
    """
    Full-resolution masks must not stay on the inference device once they are on the host.

    Ultralytics keeps the Results it returned on ``predictor.results``, so an ensemble that holds
    every member loaded at once holds one frame of device-side masks per member. At 3840x2160
    that is over a gigabyte each, and it is what runs a 24 GB card out of memory partway through
    a multi-model sweep.
    """

    class _FakePredictor:
        def __init__(self):
            self.results = None

    class _FakeMasks:
        data = np.zeros((1, 200, 200), dtype=bool)

        def cpu(self):
            return self

        def numpy(self):
            return self

    class _FakeResult:
        masks = None

    class _FakeModel:
        def __init__(self, masks):
            self.predictor = TestDeviceResultRelease._FakePredictor()
            self.results_at_return = []
            self._masks = masks

        def __call__(self, _img, **_kwargs):
            result = TestDeviceResultRelease._FakeResult()
            result.masks = self._masks
            # What ultralytics does: keep a reference to what it just handed back
            self.predictor.results = [result]
            return [result]

    def setUp(self):
        self.models = {name: self._FakeModel(self._FakeMasks()) for name in ("sam_b", "sam_l")}
        self._orig_loader = converter.load_sam_model
        converter.load_sam_model = lambda name, **_kwargs: self.models[name]

        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.img_path = root / "images" / "sample.jpg"
        self.img_path.parent.mkdir()
        cv2.imwrite(str(self.img_path), np.zeros((200, 200, 3), np.uint8))
        self.hbb_dir = root / "labels_hbb"
        self.hbb_dir.mkdir()
        (self.hbb_dir / "sample.txt").write_text("0 100 100 40 40\n")

    def tearDown(self):
        converter.load_sam_model = self._orig_loader
        self.tmp.cleanup()

    def test_every_model_in_the_ensemble_is_released(self):
        converter.hbb2obb(img_path=self.img_path, hbb_dir=self.hbb_dir, sam_models=["sam_b", "sam_l"])
        for name, model in self.models.items():
            self.assertIsNone(model.predictor.results, f"{name} still pins its device-side masks")

    def test_a_model_that_produced_no_masks_is_released_too(self):
        self.models["sam_b"] = self._FakeModel(None)
        converter.hbb2obb(img_path=self.img_path, hbb_dir=self.hbb_dir, sam_models=["sam_b"])
        self.assertIsNone(self.models["sam_b"].predictor.results)

    def test_a_model_with_no_predictor_yet_is_not_an_error(self):
        converter.release_device_results(object())

    def test_the_image_and_its_embedding_are_released_too(self):
        """
        Both stay None on the prompted path, which never calls set_image(). Naming them is what
        keeps that true: a version that started caching the encoder output would otherwise pin
        one per ensemble member for as long as the model is loaded, and reuse it next frame.
        """
        model = self._FakeModel(self._FakeMasks())
        model.predictor.im = object()
        model.predictor.features = object()
        converter.release_device_results(model)
        self.assertIsNone(model.predictor.im)
        self.assertIsNone(model.predictor.features)


if __name__ == "__main__":
    unittest.main()


class TestConfidenceSidecar(unittest.TestCase):
    """save_confidence_annotations writes the scores beside the labels, not inside them."""

    def test_scores_are_written_one_per_line_and_row_aligned(self):
        obb_annotations = np.array(
            [
                [0, 100, 100, 300, 100, 300, 200, 100, 200],
                [1, 400, 400, 600, 400, 600, 500, 400, 500],
            ]
        )
        confidences = [0.7321, 0.0]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img_path = root / "images" / "sample.jpg"
            img_path.parent.mkdir()

            save_obb_annotations(obb_annotations, root / "labels_obb", img_path)
            save_confidence_annotations(confidences, root / "labels_confidence", img_path)

            labels = (root / "labels_obb" / "sample.txt").read_text().splitlines()
            scores = (root / "labels_confidence" / "sample.txt").read_text().splitlines()

            # The label file keeps its nine standard fields; the scores live next door, row-aligned.
            self.assertEqual([len(line.split()) for line in labels], [9, 9])
            self.assertEqual(len(scores), len(labels))
            self.assertAlmostEqual(float(scores[0]), 0.7321, places=4)
            self.assertAlmostEqual(float(scores[1]), 0.0, places=4)

    def test_the_directory_defaults_beside_the_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            img_path = Path(tmp) / "images" / "sample.jpg"
            img_path.parent.mkdir()
            save_confidence_annotations([0.5], None, img_path)
            self.assertTrue((Path(tmp) / "labels_confidence" / "sample.txt").is_file())


class TestSignedMorphology(unittest.TestCase):
    """
    The morphological kernel is one signed axis: positive opens, negative closes, zero is off.

    Closing earns its place because the caller keeps the largest contour only. A vehicle split by
    glare or an occluding pole loses the smaller piece permanently, and this is the only step that
    runs early enough to put it back.
    """

    @staticmethod
    def split_blob():
        """Two rectangles three pixels apart, with a thin spur off the side of the second."""
        mask = np.zeros((60, 80), bool)
        mask[20:40, 10:34] = True
        mask[20:40, 37:50] = True
        mask[29:31, 50:62] = True
        return mask

    @staticmethod
    def fragments(mask):
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        return len(contours)

    def test_a_positive_kernel_opens_and_can_only_remove(self):
        mask = self.split_blob()
        opened = converter.apply_morphological_opening(mask, 0.2)
        self.assertLess(opened.sum(), mask.sum())
        self.assertFalse((opened & ~mask).any())  # nothing was added

    def test_a_negative_kernel_closes_and_can_only_add(self):
        mask = self.split_blob()
        closed = converter.apply_morphological_opening(mask, -0.2)
        self.assertGreater(closed.sum(), mask.sum())
        self.assertFalse((~closed & mask).any())  # nothing was removed

    def test_closing_rejoins_a_fragmented_mask(self):
        """The point of the negative half of the axis: two pieces become one contour."""
        mask = self.split_blob()
        self.assertEqual(self.fragments(mask), 2)
        self.assertEqual(self.fragments(converter.apply_morphological_opening(mask, -0.2)), 1)

    def test_opening_does_not_rejoin_anything(self):
        mask = self.split_blob()
        self.assertEqual(self.fragments(converter.apply_morphological_opening(mask, 0.2)), 2)

    def test_the_sign_chooses_the_operation_not_the_kernel_size(self):
        """Equal magnitudes must differ only in direction, never in how far they reach."""
        mask = self.split_blob()
        opened = converter.apply_morphological_opening(mask, 0.2)
        closed = converter.apply_morphological_opening(mask, -0.2)
        self.assertNotEqual(opened.sum(), closed.sum())
        # A closing then an opening at the same magnitude lands back inside the closing
        self.assertTrue((converter.apply_morphological_opening(closed, 0.2) <= closed).all())

    def test_zero_is_off_and_returns_the_mask_untouched(self):
        mask = self.split_blob()
        self.assertIs(converter.apply_morphological_opening(mask, 0.0), mask)

    def test_an_empty_or_missing_mask_survives_either_sign(self):
        for kernel in (0.2, -0.2):
            self.assertIsNone(converter.apply_morphological_opening(None, kernel))
            empty = np.zeros((10, 10), bool)
            self.assertFalse(converter.apply_morphological_opening(empty, kernel).any())


class TestFragmentMerging(unittest.TestCase):
    """A mask split by an occluder is fitted as one object, not as its larger half."""

    def setUp(self):
        self.img_width, self.img_height = 640, 480
        # One HBB around a 200x60 vehicle lying along x
        self.hbb_boxes = np.array([[0, 200, 200, 400, 260]], dtype=float)

    def split_mask(self, gap_x0=290, gap_x1=310):
        """A vehicle mask cut in two by a vertical occluder, inside the HBB."""
        mask = np.zeros((self.img_height, self.img_width), dtype=bool)
        mask[210:250, 210:390] = True
        mask[:, gap_x0:gap_x1] = False
        return [np.array([mask])]

    def obb_width(self, row):
        xs = np.asarray(row[1::2], dtype=float)
        return float(xs.max() - xs.min())

    def test_a_split_mask_is_fitted_as_one_object(self):
        masks = self.split_mask()
        merged, _, _, _ = create_obb_annotations_multi_model(
            self.hbb_boxes, masks, opening_kernel_percentage=0.0, fragment_ratio=0.1
        )
        largest_only, _, _, _ = create_obb_annotations_multi_model(
            self.hbb_boxes, masks, opening_kernel_percentage=0.0, fragment_ratio=0.0
        )
        self.assertGreater(
            self.obb_width(merged[0]),
            self.obb_width(largest_only[0]) + 20,
            "merging the two pieces should span the whole vehicle, not one half",
        )
        self.assertGreater(self.obb_width(merged[0]), 160, "the merged box should span both pieces")

    def test_a_piece_below_the_floor_is_left_out(self):
        # A speck far from the vehicle: 4x4 px against a 180x40 body, well under a tenth of it.
        mask = np.zeros((self.img_height, self.img_width), dtype=bool)
        mask[210:250, 210:390] = True
        mask[212:216, 380:384] = True
        masks = [np.array([mask])]
        with_floor, _, _, _ = create_obb_annotations_multi_model(
            self.hbb_boxes, masks, opening_kernel_percentage=0.0, fragment_ratio=0.1
        )
        alone, _, _, _ = create_obb_annotations_multi_model(
            self.hbb_boxes, masks, opening_kernel_percentage=0.0, fragment_ratio=0.0
        )
        np.testing.assert_array_equal(with_floor[0], alone[0])

    def test_a_single_piece_writes_the_contour_it_always_did(self):
        """The stored contour is untouched wherever nothing is merged, so polygon output cannot move."""
        mask = np.zeros((self.img_height, self.img_width), dtype=bool)
        mask[210:250, 210:390] = True
        masks = [np.array([mask])]
        merged_boxes, _, merged_contours, _ = create_obb_annotations_multi_model(
            self.hbb_boxes, masks, opening_kernel_percentage=0.0, fragment_ratio=0.1
        )
        old_boxes, _, old_contours, _ = create_obb_annotations_multi_model(
            self.hbb_boxes, masks, opening_kernel_percentage=0.0, fragment_ratio=0.0
        )
        np.testing.assert_array_equal(merged_boxes[0], old_boxes[0])
        np.testing.assert_array_equal(merged_contours[0], old_contours[0])

    def test_bridging_a_gap_does_not_raise_the_confidence(self):
        """Rectangularity is the pieces' own area over the fitted rect, never the hull's."""
        masks = self.split_mask()
        _, _, contours, confidences = create_obb_annotations_multi_model(
            self.hbb_boxes, masks, opening_kernel_percentage=0.0, fragment_ratio=0.1
        )
        hull_area = cv2.contourArea(contours[0])
        rect = cv2.minAreaRect(contours[0])
        self.assertLess(
            confidences[0],
            min(hull_area / (rect[1][0] * rect[1][1]), 1.0),
            "the gap must count against the score, not be filled in by the hull",
        )

    def test_the_default_is_a_tenth_of_the_largest_piece(self):
        self.assertEqual(converter.DEFAULT_FRAGMENT_RATIO, 0.1)


class TestMergeFragmentContours(unittest.TestCase):
    def contour(self, x0, y0, x1, y1):
        return np.array([[[x0, y0]], [[x1, y0]], [[x1, y1]], [[x0, y1]]], dtype=np.int32)

    def test_a_ratio_of_zero_keeps_the_largest_alone(self):
        big, small = self.contour(0, 0, 100, 100), self.contour(200, 0, 250, 50)
        self.assertEqual(len(converter.merge_fragment_contours([big, small], big, 0.0)), 1)

    def test_the_largest_always_comes_first(self):
        big, small = self.contour(0, 0, 100, 100), self.contour(200, 0, 250, 50)
        parts = converter.merge_fragment_contours([small, big], big, 0.1)
        np.testing.assert_array_equal(parts[0], big)
        self.assertEqual(len(parts), 2)

    def test_the_floor_is_relative_to_the_largest_piece(self):
        big = self.contour(0, 0, 100, 100)  # 10000 px
        small = self.contour(200, 0, 220, 20)  # 400 px, 4% of it
        self.assertEqual(len(converter.merge_fragment_contours([big, small], big, 0.1)), 1)
        self.assertEqual(len(converter.merge_fragment_contours([big, small], big, 0.03)), 2)


def rotated_mask(center=(200, 150), size=(120, 18), angle=30.0, shape=(300, 400)):
    """A boolean mask of one rotated rectangle."""
    mask = np.zeros(shape, np.uint8)
    cv2.fillPoly(mask, [np.round(cv2.boxPoints((center, size, angle))).astype(np.int32)], 1)
    return mask.astype(bool)


class TestMasksToObbs(unittest.TestCase):
    """The mask cleaning of the conversion, for masks that no HBB prompted."""

    def split_mask(self):
        mask = np.zeros((300, 400), dtype=bool)
        mask[100:140, 100:280] = True
        mask[:, 180:200] = False
        return mask

    def test_a_mask_converts_as_it_does_behind_a_prompt(self):
        """
        One implementation serves both paths. The box is drawn wide of the mask, so the pipeline
        clips nothing, and close enough that the same contours are valid.
        """
        masks = [rotated_mask(), rotated_mask(angle=-50.0), self.split_mask()]
        for mask in masks:
            ys, xs = np.nonzero(mask)
            box = np.array([[3, xs.min() - 2, ys.min() - 2, xs.max() + 2, ys.max() + 2]], dtype=float)
            for kernel in (0.0, 0.15, -0.2):
                for ratio in (0.0, 0.1):
                    for float_corners in (False, True):
                        with self.subTest(kernel=kernel, ratio=ratio, float_corners=float_corners):
                            obbs, _, contours, scores = create_obb_annotations_multi_model(
                                box, [[mask]], kernel, ratio, float_corners=float_corners
                            )
                            result = masks_to_obbs([mask], [3], None, kernel, ratio, float_corners=float_corners)
                            np.testing.assert_array_equal(result.obbs, obbs)
                            np.testing.assert_array_equal(result.contours[0], contours[0])
                            self.assertEqual(result.confidences, scores)
                            self.assertFalse(result.fallbacks.any())

    def test_labels_default_to_zero_and_are_carried_otherwise(self):
        masks = np.stack([rotated_mask(), rotated_mask(angle=80.0)])
        self.assertEqual(masks_to_obbs(masks).obbs[:, 0].tolist(), [0, 0])
        self.assertEqual(masks_to_obbs(masks, labels=[4, 2]).obbs[:, 0].tolist(), [4, 2])

    def test_a_mask_with_no_valid_contour_falls_back_to_its_own_upright_box(self):
        """Specks spread over a wide area: none holds a tenth of the box around them all."""
        mask = np.zeros((300, 400), dtype=bool)
        for x, y in ((50, 60), (200, 60), (50, 160), (200, 160)):
            mask[y : y + 6, x : x + 6] = True
        result = masks_to_obbs([mask], labels=[1], opening_kernel_percentage=0.0)
        self.assertEqual(result.obbs.tolist(), [[1, 50, 60, 205, 60, 205, 165, 50, 165]])
        self.assertEqual(result.confidences, [0.0])
        self.assertEqual(result.contours, [None])
        self.assertEqual(result.fallbacks.tolist(), [True])

    def test_with_float_corners_the_fallback_box_spans_its_pixels_from_the_image_edge(self):
        mask = np.zeros((300, 400), dtype=bool)
        mask[0:2, 0:40] = True
        mask[298:300, 360:400] = True
        result = masks_to_obbs([mask], opening_kernel_percentage=0.0, float_corners=True)
        self.assertEqual(result.fallbacks.tolist(), [True])
        self.assertEqual(result.obbs.tolist(), [[0, 0, 0, 400, 0, 400, 300, 0, 300]])

    def test_the_fallback_box_is_of_the_mask_as_given(self):
        """An opening that removes the whole mask still leaves the box it had."""
        mask = np.zeros((300, 400), dtype=bool)
        mask[100:102, 100:140] = True
        result = masks_to_obbs([mask], opening_kernel_percentage=0.15)
        self.assertEqual(result.obbs.tolist(), [[0, 100, 100, 139, 100, 139, 101, 100, 101]])
        self.assertEqual(result.fallbacks.tolist(), [True])

    def test_a_mask_without_a_box_gives_no_row_and_the_indices_say_which(self):
        empty, line = np.zeros((300, 400), dtype=bool), np.zeros((300, 400), dtype=bool)
        line[100, 50:90] = True
        masks = [empty, rotated_mask(), line, rotated_mask(angle=80.0)]
        result = masks_to_obbs(
            masks, labels=[5, 6, 7, 8], confidences=[0.1, 0.2, 0.3, 0.4], confidence_source="detector"
        )
        self.assertEqual(result.indices.tolist(), [1, 3])
        self.assertEqual(result.obbs[:, 0].tolist(), [6, 8])
        self.assertEqual(result.confidences, [0.2, 0.4])

    def test_no_masks_and_no_boxes_give_an_empty_result(self):
        for masks in ([], np.zeros((0, 300, 400), dtype=bool), [np.zeros((300, 400), dtype=bool)]):
            result = masks_to_obbs(masks)
            self.assertEqual(result.obbs.shape, (0, 9))
            self.assertEqual((result.confidences, result.contours), ([], []))
            self.assertEqual((len(result.indices), len(result.fallbacks)), (0, 0))

    def test_the_confidence_source_picks_the_score(self):
        mask = [rotated_mask()]
        conversion = masks_to_obbs(mask).confidences[0]
        self.assertTrue(0.0 < conversion <= 1.0)
        self.assertEqual(masks_to_obbs(mask, confidences=[0.5]).confidences, [conversion])
        self.assertEqual(masks_to_obbs(mask, confidences=[0.5], confidence_source="detector").confidences, [0.5])
        combined = masks_to_obbs(mask, confidences=[0.5], confidence_source="combined").confidences[0]
        self.assertAlmostEqual(combined, 0.5 * conversion)

    def test_zero_one_and_zero_255_masks_read_as_boolean_ones(self):
        mask = rotated_mask()
        expected = masks_to_obbs([mask]).obbs
        for same in (mask.astype(np.uint8), mask.astype(np.uint8) * 255, mask.astype(np.float32)):
            np.testing.assert_array_equal(masks_to_obbs([same]).obbs, expected)

    def test_the_masks_are_not_written_through(self):
        mask = self.split_mask()
        before = mask.copy()
        masks_to_obbs([mask], opening_kernel_percentage=-0.3)
        np.testing.assert_array_equal(mask, before)

    def test_what_is_not_one_binary_mask_per_object_is_refused(self):
        mask = rotated_mask()
        instance_ids = mask.astype(np.int32) + rotated_mask(center=(200, 220)).astype(np.int32) * 2
        for bad in (instance_ids, mask * np.linspace(0.1, 0.9, 400), -mask.astype(np.int32)):
            with self.assertRaisesRegex(ValueError, "mask 0 is not binary"):
                masks_to_obbs([bad])
        with self.assertRaisesRegex(ValueError, "one .height, width. array per object"):
            masks_to_obbs(mask)

    def test_mismatched_or_missing_arguments_are_refused(self):
        mask = [rotated_mask()]
        for kwargs in (
            {"labels": [0, 1]},
            {"confidences": []},
            {"confidence_source": "combined"},
            {"confidence_source": "nonsense"},
        ):
            with self.subTest(**kwargs), self.assertRaises(ValueError):
                masks_to_obbs(mask, **kwargs)

    def test_the_result_goes_straight_to_the_writers(self):
        speck = np.zeros((300, 400), dtype=bool)
        speck[10:12, 10:40] = True
        result = masks_to_obbs([rotated_mask(), speck], labels=[1, 2], float_corners=True)
        with tempfile.TemporaryDirectory() as tmp:
            root, img_path = Path(tmp), Path(tmp) / "images" / "f.jpg"
            save_obb_annotations(result.obbs, root / "obb", img_path, result.confidences)
            save_polygon_annotations(result.contours, result.obbs, root / "poly", img_path, result.confidences)
            obb_lines = (root / "obb" / "f.txt").read_text().splitlines()
            polygon_lines = (root / "poly" / "f.txt").read_text().splitlines()
        self.assertEqual([line.split()[0] for line in obb_lines], ["1", "2"])
        self.assertEqual(polygon_lines[1], obb_lines[1], "a fallback polygon is its OBB line")


def rasterized_rectangle(center, size, angle, shape=(160, 160)):
    """
    A rotated rectangle's corners, measured from the image edge, and its mask: every pixel whose
    center, half a pixel in from its own edges, lies inside.
    """
    along = np.array([np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))])
    across = np.array([-along[1], along[0]])
    u, v = along * size[0] / 2, across * size[1] / 2
    corners = np.array(center) + np.array([-u - v, u - v, u + v, -u + v])

    ys, xs = np.mgrid[: shape[0], : shape[1]] + 0.5
    offsets = np.stack([xs - center[0], ys - center[1]], axis=-1)
    mask = (np.abs(offsets @ along) <= size[0] / 2) & (np.abs(offsets @ across) <= size[1] / 2)
    return corners, mask


class TestCornersLieOnTheImage(unittest.TestCase):
    """With `float_corners` a fitted box is where its object is, in the coordinates its HBB came in."""

    SIZES = ((90, 36), (37, 15), (12, 10))
    ANGLES = np.arange(0, 91, 7.5)
    CENTERS = ((80.0, 80.0), (80.3, 80.7), (80.5, 80.25))

    def fit(self, corners, mask):
        """The same rectangle through both entry points: its mask alone, and behind its own HBB."""
        hbb = np.array([[0, *corners.min(axis=0), *corners.max(axis=0)]])
        prompt = scale_bounding_boxes(MockAnnotations(hbb, (160, 160)), 0.1)
        prompted = create_obb_annotations_multi_model(prompt, [[mask]], 0.0, fallback_boxes=hbb, float_corners=True)
        alone = masks_to_obbs([mask], opening_kernel_percentage=0.0, float_corners=True)
        self.assertIsNotNone(prompted[2][0])
        self.assertFalse(alone.fallbacks.any())
        return [obbs[0][1:].reshape(4, 2) for obbs in (prompted[0], alone.obbs)]

    def test_the_center_is_the_rectangles_at_every_angle_and_size(self):
        for size in self.SIZES:
            errors = []
            for angle in self.ANGLES:
                for center in self.CENTERS:
                    corners, mask = rasterized_rectangle(center, size, angle)
                    errors.append([quad.mean(axis=0) - center for quad in self.fit(corners, mask)])
            errors = np.array(errors)
            with self.subTest(size=size):
                self.assertLess(np.abs(errors.mean(axis=0)).max(), 0.05, "no shift on average")
                self.assertLess(np.abs(errors).max(), 0.5, "and none of half a pixel on any one box")

    def test_an_upright_box_shares_its_hbbs_center_and_is_one_pixel_smaller(self):
        """The fit runs through pixel centers, so it stops half a pixel short of the object on each side."""
        for width, height in self.SIZES:
            corners, mask = rasterized_rectangle((80 + width % 2 / 2, 80 + height % 2 / 2), (width, height), 0)
            self.assertEqual(mask.sum(), width * height)
            for quad in self.fit(corners, mask):
                with self.subTest(width=width, height=height):
                    np.testing.assert_allclose(quad.min(axis=0), corners.min(axis=0) + 0.5, atol=0.0051)
                    np.testing.assert_allclose(quad.max(axis=0), corners.max(axis=0) - 0.5, atol=0.0051)


class TestObjectsCutOffByTheImageEdge(unittest.TestCase):
    """With `float_corners` a box reaches the last pixel of an object that the image edge cuts off."""

    WIDTH, HEIGHT = 160, 120
    # The object's own extent, measured from the image edge: one at each edge, and two in a corner
    OBJECTS = {
        "left": (0, 40, 30, 60),
        "top": (50, 0, 80, 20),
        "right": (130, 40, 160, 60),
        "bottom": (50, 100, 80, 120),
        "top left": (0, 0, 30, 20),
        "bottom right": (130, 100, 160, 120),
    }
    INSIDE = (50, 40, 80, 60)

    def convert(self, extent, hbb=None, scale=0.05, kernel=0.0, **kwargs):
        """The envelope of the OBB fitted to an upright object, the mask it was fitted to and the object's own."""
        x1, y1, x2, y2 = extent
        mask = np.zeros((self.HEIGHT, self.WIDTH), dtype=bool)
        mask[y1:y2, x1:x2] = True
        boxes = np.array([[0, *(hbb or extent)]], dtype=float)
        prompt = scale_bounding_boxes(MockAnnotations(boxes, (self.WIDTH, self.HEIGHT)), scale)
        obbs, masks, contours, _ = create_obb_annotations_multi_model(
            prompt, [[mask]], kernel, fallback_boxes=boxes, **kwargs
        )
        self.assertIsNotNone(contours[0])
        quad = obbs[0][1:].reshape(4, 2)
        return [*quad.min(axis=0).tolist(), *quad.max(axis=0).tolist()], masks[0], mask

    def edge_flags(self, extent):
        """What `hbb2obb-eval --exclude_edge_cases` and the `truncated` field of Pascal VOC make of a box."""
        x1, y1, x2, y2 = extent
        frame = formats.FrameAnnotations("f", self.WIDTH, self.HEIGHT, [formats.Box(0, formats.rect(*extent))])
        with tempfile.TemporaryDirectory() as tmp:
            formats.write_set([frame], Path(tmp), "voc", ["Car"], "hbb")
            truncated = "<truncated>1</truncated>" in (Path(tmp) / "f.xml").read_text()
        points = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
        return is_edge_box({"points": points}, self.WIDTH, self.HEIGHT), truncated

    def test_the_box_runs_through_the_centers_of_the_outermost_pixels(self):
        for kernel in (0.0, 0.15, -0.1):
            for edge, (x1, y1, x2, y2) in self.OBJECTS.items():
                with self.subTest(edge=edge, kernel=kernel):
                    fitted, kept, mask = self.convert((x1, y1, x2, y2), kernel=kernel, float_corners=True)
                    self.assertEqual(fitted, [x1 + 0.5, y1 + 0.5, x2 - 0.5, y2 - 0.5])
                    np.testing.assert_array_equal(kept, mask)

    def test_the_box_is_flagged_as_reaching_the_edge(self):
        for edge, extent in self.OBJECTS.items():
            with self.subTest(edge=edge):
                fitted, _, _ = self.convert(extent, float_corners=True)
                self.assertEqual(self.edge_flags(fitted), (True, True))
        self.assertEqual(self.edge_flags(self.convert(self.INSIDE, float_corners=True)[0]), (False, False))

    def test_a_tilted_object_keeps_its_outermost_pixels(self):
        _, mask = rasterized_rectangle((6.0, 60.0), (60, 24), 30, shape=(self.HEIGHT, self.WIDTH))
        ys, xs = np.nonzero(mask)
        self.assertEqual(xs.min(), 0)
        boxes = np.array([[0, 0, ys.min(), xs.max() + 1, ys.max() + 1]], dtype=float)
        prompt = scale_bounding_boxes(MockAnnotations(boxes, (self.WIDTH, self.HEIGHT)), 0.05)
        _, masks, _, _ = create_obb_annotations_multi_model(prompt, [[mask]], 0.0, float_corners=True)
        np.testing.assert_array_equal(masks[0], mask)

    def test_whole_pixel_output_drops_the_outermost_row_and_column(self):
        expected = {
            "left": [1, 40, 29, 59],
            "top": [50, 1, 79, 19],
            "right": [130, 40, 158, 59],
            "bottom": [50, 100, 79, 118],
            "top left": [1, 1, 29, 19],
            "bottom right": [130, 100, 158, 118],
        }
        for edge, extent in self.OBJECTS.items():
            with self.subTest(edge=edge):
                self.assertEqual(self.convert(extent)[0], expected[edge])

    def test_a_scaled_box_that_stops_short_of_the_image_edge_still_cuts_the_mask(self):
        """The mask runs from edge to edge and the scaled HBB does not: nothing outside it enters the OBB."""
        for scale in (0.05, -0.05):
            with self.subTest(scale=scale):
                fitted, _, _ = self.convert(
                    (0, 40, self.WIDTH, 60), hbb=(20, 40, 140, 60), scale=scale, float_corners=True
                )
                margin = 120 * scale
                self.assertEqual([fitted[0], fitted[2]], [20 - margin + 1.5, 140 + margin - 0.5])


class TestFloatCorners(unittest.TestCase):
    """`float_corners` keeps what the fit found; without it every corner is a whole pixel, as before."""

    def setUp(self):
        self.mask = rotated_mask(size=(40, 18), angle=27.0)
        ys, xs = np.nonzero(self.mask)
        self.box = np.array([[1, xs.min() - 3, ys.min() - 3, xs.max() + 3, ys.max() + 3]], dtype=float)

    def convert(self, masks, **kwargs):
        return create_obb_annotations_multi_model(self.box, [masks], opening_kernel_percentage=0.0, **kwargs)

    def test_the_default_is_an_integer_array(self):
        obbs = self.convert([self.mask])[0]
        self.assertTrue(np.issubdtype(obbs.dtype, np.integer))

    def test_the_corners_are_the_fitted_ones_at_the_canonical_precision(self):
        obbs, _, contours, _ = self.convert([self.mask], float_corners=True)
        fitted = cv2.boxPoints(cv2.minAreaRect(contours[0])).astype(float)
        self.assertTrue((obbs[0][1:] != np.trunc(obbs[0][1:])).any(), "the fixture must have fractional corners")
        fitted += 0.5  # contour points are pixel indices, corners are measured from the image edge
        canonical = formats.canonicalize([formats.FrameAnnotations("f", 400, 300, [formats.Box(1, fitted)])])
        np.testing.assert_array_equal(obbs[0][1:].reshape(4, 2), canonical[0].boxes[0].quad)

    def test_only_the_corners_change(self):
        whole, _, whole_contours, whole_scores = self.convert([self.mask])
        kept, _, kept_contours, kept_scores = self.convert([self.mask], float_corners=True)
        self.assertEqual(kept[0][0], whole[0][0])
        fitted = cv2.boxPoints(cv2.minAreaRect(whole_contours[0])).reshape(-1)
        np.testing.assert_array_equal(whole[0][1:], fitted.astype(np.int32))
        np.testing.assert_allclose(kept[0][1:], fitted + 0.5, atol=0.0051)
        np.testing.assert_array_equal(kept_contours[0], whole_contours[0])
        self.assertEqual(kept_scores, whole_scores)

    def test_a_fallback_keeps_the_hbb_as_read(self):
        original = np.array([[1, 100.4, 99.625, 299.5, 200.2]])
        obbs = self.convert([], float_corners=True, fallback_boxes=original)[0]
        self.assertEqual(obbs[0].tolist(), [1, 100.4, 99.62, 299.5, 99.62, 299.5, 200.2, 100.4, 200.2])

    def test_a_corner_just_below_zero_is_not_written_as_minus_zero(self):
        self.assertEqual(str(converter.hbb_corners([0, -0.001, 0, 5, 5], float_corners=True)[0]), "0.0")

    def test_every_output_derives_from_the_same_canonical_corners(self):
        """
        Absolute labels, normalized labels and the integer formats made from either must agree.
        The corners sit on the ties where rounding twice from different sources disagrees.
        """
        width, height = 3840, 2160
        obbs = np.array([[0, *converter.hbb_corners([0, 11.495, 12.505, 30.4951, 40.5049], float_corners=True)]])
        with tempfile.TemporaryDirectory() as tmp:
            root, img_path = Path(tmp), Path(tmp) / "images" / "f.jpg"
            save_obb_annotations(obbs, root / "absolute", img_path)
            save_obb_annotations(obbs, root / "normalized", img_path, normalize=True, img_shape=(width, height))
            frames = [
                formats.canonicalize(
                    [formats.FrameAnnotations("f", width, height, formats.read_yolo(root / d / "f.txt", width, height))]
                )[0]
                for d in ("absolute", "normalized")
            ]
        for frame in frames:
            np.testing.assert_array_equal(frame.boxes[0].quad.reshape(-1), obbs[0][1:])
        self.assertEqual(formats._round_quad(frames[0].boxes[0]), formats._round_quad(frames[1].boxes[0]))

    def test_absolute_labels_carry_the_fraction_and_whole_numbers_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            img_path = Path(tmp) / "images" / "f.jpg"
            save_obb_annotations(np.array([[2, 10.25, 11.5, 30.0, 11, 30, 40, -1.75, 100]]), Path(tmp), img_path)
            self.assertEqual((Path(tmp) / "f.txt").read_text(), "2 10.25 11.5 30 11 30 40 -1.75 100\n")
