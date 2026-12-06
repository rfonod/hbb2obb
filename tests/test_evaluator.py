import tempfile
from pathlib import Path

import numpy as np
import pytest
from shapely.geometry import Polygon

from hbb2obb.evaluator import (
    calculate_obb_iou,
    evaluate_obb,
    format_bbox,
    format_table,
    iou_fractions,
    is_edge_box,
    looks_normalized,
    match_boxes,
    obb_orientation,
    orientation_error,
    parse_obb_file,
    print_results,
)


class TestEvaluatorUtils:
    def test_parse_obb_file(self, gt_dir):
        """Test parsing an OBB file."""
        sample_file = list(gt_dir.glob('*.txt'))[0]
        boxes = parse_obb_file(sample_file)

        # Check that boxes are parsed correctly
        assert isinstance(boxes, list)
        assert len(boxes) > 0
        assert 'label' in boxes[0]
        assert 'points' in boxes[0]
        assert 'polygon' in boxes[0]
        assert isinstance(boxes[0]['points'], list)
        assert isinstance(boxes[0]['polygon'], Polygon)

    def test_calculate_obb_iou(self, sample_obb_boxes):
        """Test IoU calculation between oriented bounding boxes."""
        # Test same polygon (IoU = 1.0)
        box1 = sample_obb_boxes[0]
        iou = calculate_obb_iou(box1['polygon'], box1['polygon'])
        assert iou == 1.0

        # Test disjoint polygons (IoU = 0.0)
        box2 = sample_obb_boxes[1]
        iou = calculate_obb_iou(box1['polygon'], box2['polygon'])
        assert iou == 0.0

        # Test overlapping polygons
        overlap_poly = Polygon([[150, 150], [150, 250], [250, 250], [250, 150]])
        iou = calculate_obb_iou(box1['polygon'], overlap_poly)
        assert 0.0 < iou < 1.0

        # Check the value is correct (area of intersection / area of union)
        box1_area = box1['polygon'].area
        overlap_area = overlap_poly.area
        intersection_area = box1['polygon'].intersection(overlap_poly).area
        expected_iou = intersection_area / (box1_area + overlap_area - intersection_area)
        assert abs(iou - expected_iou) < 1e-10

    def test_match_boxes(self, sample_gt_boxes, sample_pred_boxes):
        """Test matching ground truth boxes to prediction boxes."""
        # Create simplified test boxes with string identifiers
        test_gt = [{'id': '1', 'label': 'Car', 'polygon': sample_gt_boxes[0]['polygon']}]
        test_pred = [{'id': '2', 'label': 'Car', 'polygon': sample_pred_boxes[0]['polygon']}]

        matches, unmatched_gt, unmatched_pred = match_boxes(test_gt, test_pred, iou_threshold=0.1, class_agnostic=False)

        # Basic checks on the outputs
        assert isinstance(matches, list)
        assert isinstance(unmatched_gt, list)
        assert isinstance(unmatched_pred, list)

        # Should match since IoU > threshold
        assert len(matches) > 0

    def test_is_edge_box(self, sample_obb_boxes):
        """Test detection of edge boxes."""
        # Non-edge box
        box = sample_obb_boxes[0]
        assert not is_edge_box(box, 1000, 1000, tolerance=1)

        # Edge box (touching left edge)
        edge_box = {
            'label': 0,
            'points': [[0, 100], [0, 200], [50, 200], [50, 100]],
            'polygon': Polygon([[0, 100], [0, 200], [50, 200], [50, 100]]),
        }
        assert is_edge_box(edge_box, 1000, 1000, tolerance=1)

        # Test with tolerance
        near_edge_box = {
            'label': 0,
            'points': [[5, 100], [5, 200], [55, 200], [55, 100]],
            'polygon': Polygon([[5, 100], [5, 200], [55, 200], [55, 100]]),
        }
        assert is_edge_box(near_edge_box, 1000, 1000, tolerance=5)
        assert not is_edge_box(near_edge_box, 1000, 1000, tolerance=4)

    def test_format_bbox(self, sample_gt_boxes):
        """Test bbox formatting for display."""
        box = sample_gt_boxes[0]
        formatted = format_bbox(box)
        assert isinstance(formatted, str)
        assert "Car" in formatted  # Label should be in the formatted string
        assert "100.0,100.0" in formatted  # Check for coordinate formatting instead
        assert "200.0,200.0" in formatted  # Check for another coordinate


class TestEvaluator:
    def test_evaluate_obb_with_real_data(self, gt_dir, pred_dir):
        """Test the OBB evaluation function with real data."""
        results = evaluate_obb(gt_dir=gt_dir, pred_dir=pred_dir, iou_threshold=0.1)

        # Check that results contain expected fields
        assert 'total_gt' in results
        assert 'total_pred' in results
        assert 'total_matches' in results
        assert 'avg_iou' in results
        assert 'std_iou' in results
        assert 'class_stats' in results

        # Basic sanity checks
        assert results['total_gt'] > 0
        assert results['total_pred'] > 0
        assert 0.0 <= results['avg_iou'] <= 1.0

    def test_evaluate_obb_with_excluded_classes(self, gt_dir, pred_dir):
        """Test OBB evaluation with excluded classes."""
        # First run without exclusions
        results_all = evaluate_obb(gt_dir=gt_dir, pred_dir=pred_dir, iou_threshold=0.1)

        # Run with exclusion of class 3 (Motorcycle from classes.yaml)
        results_excluded = evaluate_obb(gt_dir=gt_dir, pred_dir=pred_dir, excluded_classes=[3], iou_threshold=0.1)

        # Should have fewer GT and pred boxes when excluding a class
        assert results_excluded['total_gt'] <= results_all['total_gt']
        assert results_excluded['total_pred'] <= results_all['total_pred']
        assert 3 not in results_excluded['class_stats'].keys()

    def test_evaluate_obb_class_agnostic(self, gt_dir, pred_dir):
        """Test OBB evaluation with class-agnostic setting."""
        # Run with normal class-specific matching
        results_specific = evaluate_obb(gt_dir=gt_dir, pred_dir=pred_dir, iou_threshold=0.1, class_agnostic=False)

        # Run with class-agnostic matching
        results_agnostic = evaluate_obb(gt_dir=gt_dir, pred_dir=pred_dir, iou_threshold=0.1, class_agnostic=True)

        # Should have more matches in class-agnostic mode
        assert results_agnostic['total_matches'] >= results_specific['total_matches']
        assert results_agnostic['cross_class_matches'] >= 0

    def test_evaluate_obb_edge_cases(self, gt_dir, pred_dir):
        """Test evaluation with edge case exclusion."""
        # Run without edge case exclusion
        results_with_edges = evaluate_obb(gt_dir=gt_dir, pred_dir=pred_dir, iou_threshold=0.1)

        # Run with edge case exclusion
        results_no_edges = evaluate_obb(
            gt_dir=gt_dir,
            pred_dir=pred_dir,
            iou_threshold=0.1,
            exclude_edge_cases=True,
            img_width=3840,  # Using common 4K resolution
            img_height=2160,
        )

        # Should have fewer or equal GT boxes when excluding edge cases
        assert results_no_edges['total_gt'] <= results_with_edges['total_gt']
        assert results_no_edges['total_edge_cases'] >= 0

    def test_print_results(self, gt_dir, pred_dir, capsys):
        """Test that results printing works without errors."""
        results = evaluate_obb(gt_dir=gt_dir, pred_dir=pred_dir, iou_threshold=0.1)

        # Test with plain results
        print_results(results)
        captured = capsys.readouterr()
        assert "Total Ground Truth Boxes" in captured.out
        assert "Total Predicted/Converted Boxes" in captured.out
        assert "Average IoU" in captured.out

        # Test with label map
        print_results(results, map_path=Path(__file__).parent.parent / 'data' / 'classes.yaml')
        captured = capsys.readouterr()
        assert "Car" in captured.out  # Class 0 should be printed as Car


class TestEndToEnd:
    def test_eval_workflow_with_temp_files(self, sample_gt_boxes, sample_pred_boxes):
        """Test the full evaluation workflow with temporary files."""
        with tempfile.TemporaryDirectory() as temp_dir:
            gt_dir = Path(temp_dir) / 'gt'
            pred_dir = Path(temp_dir) / 'pred'
            gt_dir.mkdir()
            pred_dir.mkdir()

            # Create a test file
            gt_file = gt_dir / 'test.txt'
            pred_file = pred_dir / 'test.txt'

            # Write sample data to files
            with open(gt_file, 'w') as f:
                for box in sample_gt_boxes:
                    if box['label'] == 'Car':
                        label = 0
                    elif box['label'] == 'Bus':
                        label = 1
                    else:
                        label = 2
                    points = box['points'].flatten().tolist()
                    line = f"{label} " + " ".join(map(str, points))
                    f.write(line + '\n')

            with open(pred_file, 'w') as f:
                for box in sample_pred_boxes:
                    if box['label'] == 'Car':
                        label = 0
                    elif box['label'] == 'Bus':
                        label = 1
                    else:
                        label = 2
                    points = box['points'].flatten().tolist()
                    line = f"{label} " + " ".join(map(str, points))
                    f.write(line + '\n')

            # Run evaluation
            results = evaluate_obb(gt_dir=gt_dir, pred_dir=pred_dir, iou_threshold=0.1)

            # Verify results
            assert 'total_gt' in results
            assert 'total_pred' in results
            assert results['total_gt'] == len(sample_gt_boxes)
            assert results['total_pred'] == len(sample_pred_boxes)


class TestCoordinateConvention:
    """
    A normalized set scored against an absolute one reports near-zero IoU with nothing visibly
    wrong, because IoU is affine-invariant and so two normalized sets score exactly as two
    absolute ones do. Only the mixed case is broken, and it has to announce itself.
    """

    ABSOLUTE = "0 100 200 300 200 300 400 100 400\n"
    NORMALIZED = "0 0.026 0.0926 0.0781 0.0926 0.0781 0.1852 0.026 0.1852\n"

    def _run(self, gt_text, pred_text):
        with tempfile.TemporaryDirectory() as temp_dir:
            gt_dir, pred_dir = Path(temp_dir) / 'gt', Path(temp_dir) / 'pred'
            gt_dir.mkdir()
            pred_dir.mkdir()
            (gt_dir / 'f.txt').write_text(gt_text)
            (pred_dir / 'f.txt').write_text(pred_text)
            return evaluate_obb(gt_dir=gt_dir, pred_dir=pred_dir, iou_threshold=0.1, no_bar=True)

    def test_a_mixed_pair_warns(self, capsys):
        self._run(self.NORMALIZED, self.ABSOLUTE)
        assert "normalized" in capsys.readouterr().out

    def test_matching_conventions_do_not_warn(self, capsys):
        self._run(self.ABSOLUTE, self.ABSOLUTE)
        assert "normalized" not in capsys.readouterr().out

        self._run(self.NORMALIZED, self.NORMALIZED)
        assert "normalized" not in capsys.readouterr().out

    def test_both_conventions_score_the_same(self):
        """IoU is affine-invariant, so normalizing a whole set cannot move the number"""
        absolute = self._run(self.ABSOLUTE, self.ABSOLUTE)
        normalized = self._run(self.NORMALIZED, self.NORMALIZED)
        assert absolute['avg_iou'] == normalized['avg_iou'] == 1.0

    def test_an_empty_frame_says_nothing_either_way(self, capsys):
        """No boxes is not evidence of a convention, and must not trigger the warning"""
        self._run("", self.ABSOLUTE)
        assert "normalized" not in capsys.readouterr().out

    def test_a_corner_past_the_frame_is_still_normalized(self, capsys):
        """
        A fitted OBB may extend past the frame, so a normalized set can hold -0.005 or 1.008.
        A strict [0, 1] test read that as absolute pixels and warned over correct numbers.
        """
        past_the_edge = "0 -0.005 0.0926 0.0781 0.0926 0.0781 1.008 -0.005 1.008\n"
        self._run(past_the_edge, self.NORMALIZED)
        assert "normalized" not in capsys.readouterr().out


def test_looks_normalized_reports_none_for_an_empty_frame():
    assert looks_normalized([]) is None
    assert looks_normalized(parse_obb_file_from_text("0 0.1 0.1 0.2 0.1 0.2 0.2 0.1 0.2\n")) is True
    assert looks_normalized(parse_obb_file_from_text("0 10 10 20 10 20 20 10 20\n")) is False


def parse_obb_file_from_text(text):
    with tempfile.TemporaryDirectory() as temp_dir:
        path = Path(temp_dir) / 'f.txt'
        path.write_text(text)
        return parse_obb_file(path)


class TestOrientationMetrics:
    """
    The scores that exist because the mean IoU saturates.

    On tight aerial boxes the mean sits near 0.88 for every setting worth considering, so two
    configurations can tie on it while differing plainly in the heading they recover. These are
    reported beside it, never optimized in its place.
    """

    @staticmethod
    def rotated(degrees, width=40.0, height=20.0):
        """A ``width`` x ``height`` rectangle turned ``degrees`` about the origin."""
        radians = np.radians(degrees)
        rotation = np.array([[np.cos(radians), -np.sin(radians)], [np.sin(radians), np.cos(radians)]])
        corners = np.array([[0.0, 0.0], [width, 0.0], [width, height], [0.0, height]])
        return [tuple(rotation @ corner) for corner in corners]

    def test_orientation_follows_the_longer_side(self):
        assert obb_orientation(self.rotated(0)) == pytest.approx(0.0)
        assert obb_orientation(self.rotated(30)) == pytest.approx(30.0)
        assert obb_orientation(self.rotated(120)) == pytest.approx(120.0)

    def test_orientation_ignores_which_corner_came_first(self):
        """A box has no first corner, so reading its corners backwards is the same box."""
        corners = self.rotated(37)
        assert obb_orientation(list(reversed(corners))) == pytest.approx(obb_orientation(corners))

    def test_a_box_end_for_end_is_the_same_box(self):
        """Orientations are equal modulo 180 degrees, so 179 against 1 is two degrees apart."""
        assert orientation_error(self.rotated(1), self.rotated(179)) == pytest.approx(2.0)
        assert orientation_error(self.rotated(0), self.rotated(180)) == pytest.approx(0.0)

    def test_a_right_angle_is_the_worst_disagreement(self):
        assert orientation_error(self.rotated(0), self.rotated(90)) == pytest.approx(90.0)
        assert orientation_error(self.rotated(10), self.rotated(100)) == pytest.approx(90.0)

    def test_a_square_still_answers(self):
        """Aspect ratio 1 leaves the axis genuinely ambiguous; it must not raise."""
        assert 0.0 <= obb_orientation(self.rotated(20, width=30.0, height=30.0)) < 180.0

    def test_the_iou_ladder_counts_matches_at_or_above_each_bar(self):
        fractions = iou_fractions([0.4, 0.8, 0.86, 0.95])
        assert fractions == {"0.50": 0.75, "0.75": 0.75, "0.85": 0.5, "0.90": 0.25}

    def test_an_empty_ladder_is_zero_rather_than_missing(self):
        """A grid point that matched nothing still has to write every column."""
        assert iou_fractions([]) == {"0.50": 0.0, "0.75": 0.0, "0.85": 0.0, "0.90": 0.0}

    def test_evaluating_a_set_against_itself_reports_no_error(self, gt_dir):
        results = evaluate_obb(gt_dir=gt_dir, pred_dir=gt_dir, iou_threshold=0.1)
        assert results["median_angle_error"] == pytest.approx(0.0)
        assert results["p90_angle_error"] == pytest.approx(0.0)
        assert results["iou_fractions"]["0.90"] == pytest.approx(1.0)
        assert results["median_iou"] == pytest.approx(1.0)

    def test_the_new_scores_ride_along_with_a_real_evaluation(self, gt_dir, pred_dir):
        results = evaluate_obb(gt_dir=gt_dir, pred_dir=pred_dir, iou_threshold=0.1)
        assert 0.0 <= results["median_angle_error"] <= 90.0
        assert results["median_angle_error"] <= results["p90_angle_error"]
        assert set(results["iou_fractions"]) == {"0.50", "0.75", "0.85", "0.90"}
        # The ladder can only fall as the bar rises
        shares = [results["iou_fractions"][k] for k in ("0.50", "0.75", "0.85", "0.90")]
        assert shares == sorted(shares, reverse=True)


class TestTheResolutionOfAComparison:
    """
    `sem_iou` answers a question `std_iou` cannot: whether two runs differ at all.

    The spread of the boxes stays wide however many are scored, so reading it as an error bar on
    the mean overstates the uncertainty by the square root of the box count and makes a ranking of
    noise look like a ranking.
    """

    def test_the_standard_error_shrinks_with_the_box_count(self, gt_dir, pred_dir):
        results = evaluate_obb(gt_dir=gt_dir, pred_dir=pred_dir, iou_threshold=0.1)
        expected = results["std_iou"] / np.sqrt(results["total_matches"])
        assert results["sem_iou"] == pytest.approx(expected)
        assert results["sem_iou"] < results["std_iou"]

    def test_a_set_that_matched_nothing_still_reports_one(self, gt_dir, tmp_path):
        """Every column has to be writable, including on a run that matched no box at all."""
        results = evaluate_obb(gt_dir=gt_dir, pred_dir=tmp_path, iou_threshold=0.1)
        assert results["sem_iou"] == 0


class TestTheAxisAlignedGroundTruthProblem:
    """
    A drone squared to a road grid produces ground truth that is mostly axis-aligned, and every
    percentile at or below that share is then zero at every setting. The median is the 50th, so on
    such a set it cannot separate anything; p90 sits above the mass and can. This is why the
    benchmark reports and draws p90 by default.
    """

    def test_a_mostly_axis_aligned_set_zeroes_the_median_but_not_p90(self, tmp_path):
        gt, pred = tmp_path / "gt", tmp_path / "pred"
        gt.mkdir()
        pred.mkdir()

        def box(cx, cy, angle):
            radians = np.radians(angle)
            cos, sin = np.cos(radians), np.sin(radians)
            corners = [(-20, -8), (20, -8), (20, 8), (-20, 8)]
            return [(cx + x * cos - y * sin, cy + x * sin + y * cos) for x, y in corners]

        def write(folder, angles):
            lines = []
            for i, angle in enumerate(angles):
                corners = box(200 + 100 * i, 200, angle)
                lines.append("0 " + " ".join(f"{v:.2f}" for point in corners for v in point))
            (folder / "frame.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

        # Seven of ten boxes are axis-aligned and converted exactly; the other three are off by 6°.
        write(gt, [0.0] * 7 + [30.0, 40.0, 50.0])
        write(pred, [0.0] * 7 + [36.0, 46.0, 56.0])

        results = evaluate_obb(gt_dir=gt, pred_dir=pred, iou_threshold=0.1)
        assert results["total_matches"] == 10
        assert results["median_angle_error"] == pytest.approx(0.0)
        assert results["p90_angle_error"] > 5.0


def test_the_per_class_table_lines_up_as_it_always_has():
    """
    The table printed through pandas until 1.13.0, and the documentation quotes it. Text columns
    are as wide as their widest cell; a column of numbers keeps one more space before its heading.
    """
    table = format_table(
        ["Class", "GT", "Pred", "IoU (mean ± std)"],
        [["Car", 185, np.int64(186), "0.8982 ± 0.0606"], ["Motorcycle", 2, 1, "0.6746 ± 0.0000"]],
    )
    assert table == (
        "     Class  GT  Pred IoU (mean ± std)\n"
        "       Car 185   186  0.8982 ± 0.0606\n"
        "Motorcycle   2     1  0.6746 ± 0.0000"
    )
