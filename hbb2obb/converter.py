# -*- coding: utf-8 -*-
# Author: Robert Fonod (robert.fonod@ieee.org)

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import ultralytics
from ultralytics import SAM, FastSAM

from hbb2obb import formats
from hbb2obb.utils import Annotations, get_hbb_dir
from hbb2obb.version_check import _parse_version
from hbb2obb.weights import resolve_models_dir

# Cache of loaded SAM/FastSAM model instances, keyed by the resolved weights path, so that
# repeated hbb2obb() calls (e.g. one per image in a directory) reuse an already-loaded model
# instead of reconstructing it from disk on every call.
_MODEL_CACHE: Dict[str, Any] = {}

# Re-exported so that the conversion writers and formats.write_yolo cannot drift apart, and so a
# caller reaching for it need not know which module owns it.
DEFAULT_NORMALIZED_PRECISION = formats.DEFAULT_NORMALIZED_PRECISION

# A mask piece at least this fraction of the largest piece's area is fitted together with it,
# rather than discarded. An occluder crossing a vehicle - a pole, a gantry, a wire - splits the
# mask in two, and taking the largest piece alone then fits a box to half a car. On the Songdo
# Vision OBB tuning set a piece this large appears on 8 boxes in 4245 and is a genuine part of
# the vehicle every time; below this floor the pieces are neighbours and noise.
DEFAULT_FRAGMENT_RATIO = 0.1

# The first ultralytics release that maps the SAM 3.1 checkpoint keys. Older ones load the file
# without complaint and leave the prompt encoder and mask decoder at random weights. It is also the
# floor in pyproject.toml; the check in load_sam_model covers an environment that overrides it.
SAM31_MIN_ULTRALYTICS = "8.4.148"

# OpenCV numbers a contour point by its pixel, so the center of the first pixel is at 0. HBBs and
# normalized coordinates are measured from the image edge, where that center is at 0.5.
PIXEL_CENTER = 0.5


@dataclass(frozen=True)
class ConversionStats:
    """
    What one frame's conversion produced, as opposed to what it was asked to produce.

    A fallback box is one where no usable mask or contour was found and the source HBB was
    emitted unchanged. It is recoverable afterwards only from a 0.0 confidence, and only when
    the scores were written and ``--confidence_source`` left them alone, so a run that reports
    nothing leaves a dataset release recomputing a number it should have been handed.

    ``masks_missing`` counts prompts that came back without a mask of their own: ultralytics
    drops a SAM mask whose predicted IoU is below ``conf``, so a model can return fewer masks
    than it was given boxes without returning none at all. That is the case a whole frame of
    fallbacks looks like from the inside, and nothing used to say it had happened.
    """

    boxes: int
    fallbacks: int
    masks_missing: int = 0

    @property
    def share(self) -> float:
        """Fraction of this frame's boxes that fell back, 0.0 for a frame with no boxes."""
        return self.fallbacks / self.boxes if self.boxes else 0.0


@dataclass(frozen=True)
class MaskConversion:
    """
    The OBBs ``masks_to_obbs`` fitted, one row per mask that holds a box, in the order of the masks.

    Attributes:
        obbs: ``(N, 9)`` array of ``class, x1, y1, ..., x4, y4`` in pixels, what the writers take
        confidences: One score per row, from the source ``confidence_source`` named
        contours: The contour each OBB was fitted to, as OpenCV returns it (pixel indices), None
            where the row is a fallback
        indices: The position in the input of the mask behind each row
    """

    obbs: np.ndarray
    confidences: List[float]
    contours: List[Optional[np.ndarray]]
    indices: np.ndarray

    @property
    def fallbacks(self) -> np.ndarray:
        """Boolean array, True where the row is the mask's upright bounding box rather than a fitted OBB."""
        return np.array([contour is None for contour in self.contours], dtype=bool)


def sam_checkpoint_path(model_name: str, models_dir: Optional[Path] = None) -> Path:
    """
    Where a SAM/FastSAM checkpoint lives for a given model name: ``<models_dir>/<name>.pt``,
    unless a suffix is already given, with ``models_dir`` resolved by ``weights.resolve_models_dir``.
    The one place this rule is written, so provenance can report the exact path a run resolved
    rather than a second copy of the same formula.
    """
    return resolve_models_dir(models_dir) / (model_name if model_name.endswith(".pt") else f"{model_name}.pt")


def load_sam_model(model_name: str, models_dir: Optional[Path] = None):
    """
    Load a SAM/FastSAM model by name, reusing a cached instance when one is already loaded.

    Args:
        model_name: Model name (e.g. "sam_b", "sam2.1_b", "FastSAM-s"), with or without a ".pt" suffix.
        models_dir: Checkpoint directory (default: ``$HBB2OBB_MODELS_DIR``, else ``models``)

    Returns:
        The loaded ultralytics SAM or FastSAM model instance.

    Raises:
        RuntimeError: If a SAM 3.1 model is asked for and the installed ultralytics cannot load it correctly.
    """
    if model_name.startswith("sam3.1") and _parse_version(ultralytics.__version__) < _parse_version(
        SAM31_MIN_ULTRALYTICS
    ):
        raise RuntimeError(
            f"{model_name} needs ultralytics {SAM31_MIN_ULTRALYTICS} or newer (installed: {ultralytics.__version__}); "
            "older versions load it with parts at random weights. Upgrade with: pip install -U ultralytics"
        )
    model_path = sam_checkpoint_path(model_name, models_dir)
    cache_key = str(model_path)
    if cache_key not in _MODEL_CACHE:
        _MODEL_CACHE[cache_key] = FastSAM(model_path) if "FastSAM" in model_name else SAM(model_path)
    return _MODEL_CACHE[cache_key]


def clear_model_cache() -> None:
    """
    Clear the in-process SAM/FastSAM model cache, releasing the associated memory.

    Dropping the last reference frees the weights, but on CUDA the caching allocator keeps the
    freed blocks reserved, shaped like the checkpoints that just went away. The next ensemble
    then meets a fragmented heap rather than an empty one, which is what stops a SAM image
    encoder from allocating the multi-gigabyte contiguous attention tensors it asks for. A
    benchmark clears the cache between runs precisely so the later, larger runs start clean.

    Metal keeps freed blocks reserved the same way, so an Apple Silicon run needs the same
    release; ``torch.mps`` is always importable and ``empty_cache()`` is a no-op where no
    Metal device was ever used, so the branch costs nothing off that hardware.
    """
    import torch

    _MODEL_CACHE.clear()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def release_device_results(model: Any) -> None:
    """
    Drop the ultralytics predictor's reference to the last inference's device-side results.

    ``Predictor.stream_inference`` stores the ``Results`` it yields on ``self.results``, and
    their masks stay on the inference device at full image resolution: one frame of 140 boxes
    at 3840x2160 is over a gigabyte of bool mask. ``hbb2obb`` copies what it needs to the host
    straight away, so that reference only pins device memory until the model is next called,
    and an ensemble holds one such frame per member for as long as it is loaded.
    """
    predictor = getattr(model, "predictor", None)
    if predictor is None:
        return
    predictor.results = None
    # What ultralytics' own reset_image() does. Both stay None on the prompted path, which only
    # ever calls the model directly, but naming them here is what keeps that true: a version
    # that starts caching the image embedding would otherwise pin an encoder output per member
    # for as long as the model is loaded, and reuse it on the next frame.
    for slot in ("im", "features"):
        if getattr(predictor, slot, None) is not None:
            setattr(predictor, slot, None)


def trim_device_cache(device: Any) -> None:
    """
    Release the inference device's cached blocks between frames, on Metal only.

    The caching allocator holds every block a frame reserved until the process ends, shaped
    like that frame's box count. The next frame asks for differently shaped blocks, and on a
    unified-memory Mac the reserved-but-unused remainder is real system memory: the machine
    goes into memory compression while the process's own RSS stays small, and the per-frame
    cost climbs through a directory rather than staying flat.

    CUDA is deliberately left to ``clear_model_cache``. A per-frame ``empty_cache()`` there
    synchronizes the stream, which would move the ``execution_time`` of every optimizer run
    ever measured, and no CUDA run has shown this growth.

    Args:
        device: The device inference ran on, as ultralytics resolved it (``predictor.device``),
                or None when no model was called.
    """
    if getattr(device, "type", None) != "mps":
        return

    import torch

    torch.mps.empty_cache()


def hbb2obb(
    img_path: Path,
    hbb_dir: Path = None,
    sam_models: Union[str, List[str]] = "sam_b.pt",
    imgsz: int = 1280,
    scale_factors: Union[float, Tuple[float, float], List[float]] = 0.05,
    opening_kernel_percentage: float = 0.15,
    fragment_ratio: float = DEFAULT_FRAGMENT_RATIO,
    save_img: bool = False,
    viz_dir: Path = None,
    show_hbb: bool = True,
    show_masks: bool = True,
    show_segments: bool = True,
    show_obb: bool = True,
    show_labels: bool = True,
    show_confidence: bool = False,
    model_kwargs: Dict[str, Any] = None,
    device: str = None,
    return_confidence: bool = False,
    confidence_source: str = "conversion",
    return_contours: bool = False,
    return_stats: bool = False,
    models_dir: Optional[Path] = None,
    float_corners: bool = False,
) -> Union[np.ndarray, Tuple]:
    """
    Convert HBB to OBB annotations using multiple SAM models and aggregating the masks by majority vote.

    Args:
        img_path: Path to the image
        hbb_dir: Directory containing HBB annotations
        sam_models: Name(s) of SAM model(s) to use. Multiple models can be specified to average results
        imgsz: Image size for SAM model inference
        scale_factors: Factor(s) to scale HBB bounding boxes.
                     If single value: same factor for both dimensions.
                     If two values: first for shorter side, second for longer side
        opening_kernel_percentage: Fraction of the mask's smaller dimension used as the
                     morphological kernel. Positive opens (removes thin protrusions), negative
                     closes (fills holes, rejoins fragments), 0 disables it
        fragment_ratio: Minimum area, as a fraction of the largest mask piece's, for another
                     piece to be fitted together with it rather than discarded; 0 fits the
                     largest piece alone
        save_img: Save visualization images
        viz_dir: Directory to save visualization images
        show_hbb: Show horizontal bounding boxes
        show_masks: Show segmentation masks
        show_segments: Show segmentation contours
        show_obb: Show oriented bounding boxes
        show_labels: Show class labels
        show_confidence: Print the per-OBB confidence score in the visualization
        model_kwargs: Additional keyword arguments for the SAM model
        device: Inference device, e.g. 'cpu', '0', 'cuda:0', 'mps' (default: ultralytics picks).
                     An explicit 'device' in model_kwargs takes precedence.
        return_confidence: If True, also return the per-OBB confidence scores
        confidence_source: Which score the returned confidences carry: 'conversion' (the
                     heuristic conversion-quality score), 'detector' (the confidence read
                     from the HBB input file), or 'combined' (their product)
        return_contours: If True, also return the per-object segmentation contours as OpenCV
                     returns them, in absolute pixel indices (the center of the first pixel is
                     at 0), with None where the OBB is a fallback HBB
        return_stats: If True, also return a ``ConversionStats`` for this frame
        models_dir: Checkpoint directory (default: ``$HBB2OBB_MODELS_DIR``, else ``models``)
        float_corners: If True, keep the corners, those of a fallback HBB included, to a hundredth
                     of a pixel, measured from the image edge as the HBBs are, and return a float
                     array; by default they are whole pixels, a fitted corner being a pixel index.
                     It also fits an object the image edge cuts off up to its outermost pixels,
                     which the default leaves out

    Returns:
        OBB annotations as a numpy array, with the requested extras appended in a tuple, in the
        order confidences, contours, stats. With no flag set, the array alone; with every flag,
        ``(obb_annotations, confidences, contours, stats)``.

        The confidences and contours lists are always the same length as obb_annotations.
    """
    hbb_dir = get_hbb_dir(img_path, hbb_dir)

    # Read the image
    img = cv2.imread(str(img_path))

    # Load HBB annotations and scale them
    annotations = Annotations(hbb_dir / (img_path.stem + ".txt"), img)
    bbox_prompts = scale_bounding_boxes(annotations, scale_factors)

    # Nothing to convert: SAM cannot be prompted with zero boxes
    if len(bbox_prompts) == 0:
        empty = ConversionStats(boxes=0, fallbacks=0)
        return pack_results(np.array([]), [], [], empty, return_confidence, return_contours, return_stats)

    # Convert single model to list for consistent processing
    if isinstance(sam_models, str):
        sam_models = [sam_models]

    if model_kwargs is None:
        model_kwargs = {}
    if device is not None:
        # A new dict, so a model_kwargs shared across a directory of images is never mutated;
        # an explicit device in model_kwargs still wins.
        model_kwargs = {"device": device, **model_kwargs}
    masks_all_models = []
    masks_missing = 0
    inference_device = None

    # Run each model and collect results
    for model_name in sam_models:
        model = load_sam_model(model_name, models_dir=models_dir)

        # Run inference with the model
        results = model(
            img,
            bboxes=bbox_prompts[:, 1:],
            retina_masks=True,
            exist_ok=True,
            verbose=False,
            imgsz=imgsz,
            **model_kwargs,
        )

        result = results[0]
        if result.masks is not None:
            masks = result.masks.cpu().numpy()
            masks_all_models.append(masks.data)
            # Ultralytics drops any SAM mask whose predicted IoU is below `conf`, so a model can
            # answer a prompt set with fewer masks than it was given boxes and still not answer
            # with none. Every box left without a mask of its own falls back to its HBB, which
            # used to happen in silence: `result.masks` is a zero-length Masks object in that
            # case, not None, so the warning below never fired however many boxes were lost.
            shortfall = len(bbox_prompts) - len(masks.data)
            if shortfall > 0:
                masks_missing = max(masks_missing, shortfall)
                print(
                    f"Warning: model {model_name} returned {len(masks.data)} mask(s) for "
                    f"{len(bbox_prompts)} prompt(s) in {img_path.name}",
                    file=sys.stderr,
                )
        else:
            print(f"Warning: Model {model_name} produced no masks for {img_path.name}", file=sys.stderr)

        # The masks now live on the host, so release the device copies before prompting the next
        # model rather than at the end of the loop: an ensemble sweep keeps every member loaded
        # at once, and each one holding its last frame's full-resolution masks is several
        # gigabytes that the next model's image encoder needs for its own attention tensors.
        del result, results
        release_device_results(model)
        inference_device = getattr(getattr(model, "predictor", None), "device", inference_device)

    # Hand the device's reserved blocks back before the contour pass rather than after it: the
    # encoder activations are dead by now, and the pass that follows is the memory-hungry one.
    trim_device_cache(inference_device)

    # Convert segmentation masks within HBBs to OBB annotations. The masks are kept only when
    # something will draw them; a frame of 76 objects at 3840x2160 is over half a gigabyte of
    # full-frame bool array that a run without --save_img never looks at.
    obb_annotations, aggregated_masks, contours, confidences = create_obb_annotations_multi_model(
        bbox_prompts,
        masks_all_models,
        opening_kernel_percentage,
        fragment_ratio,
        keep_masks=save_img,
        fallback_boxes=annotations.hbb_xyxy,
        float_corners=float_corners,
    )
    del masks_all_models

    stats = ConversionStats(
        boxes=len(contours),
        fallbacks=sum(c is None for c in contours),
        masks_missing=masks_missing,
    )

    # Blend in the detector confidence from the HBB file, but only when a caller actually asked
    # for it: --confidence_source is documented as a no-op unless --save_confidence or
    # --show_confidence is used, and resolving it unconditionally would also print its "missing
    # confidence column" warning for runs that never look at the confidence at all.
    if return_confidence or show_confidence:
        confidences = resolve_confidences(confidences, annotations.hbb_scores, confidence_source, img_path)

    # Save visualization images if enabled
    if save_img:
        visualize_obb_annotations(
            img,
            bbox_prompts,
            aggregated_masks,
            contours,
            obb_annotations,
            viz_dir,
            img_path,
            show_hbb=show_hbb,
            show_masks=show_masks,
            show_segments=show_segments,
            show_obb=show_obb,
            show_labels=show_labels,
            confidences=confidences,
            show_confidence=show_confidence,
        )

    return pack_results(obb_annotations, confidences, contours, stats, return_confidence, return_contours, return_stats)


def pack_results(
    obb_annotations: np.ndarray,
    confidences: List[float],
    contours: List[np.ndarray],
    stats: "ConversionStats",
    return_confidence: bool,
    return_contours: bool,
    return_stats: bool = False,
) -> Union[np.ndarray, Tuple]:
    """
    Append the optionally requested extras to the OBB annotations, in a fixed order
    (confidences, then contours, then stats). Pair with `unpack_results()`, which mirrors this
    same order, rather than reconstructing it by hand at the call site.
    """
    extras = []
    if return_confidence:
        extras.append(confidences)
    if return_contours:
        extras.append(contours)
    if return_stats:
        extras.append(stats)

    return (obb_annotations, *extras) if extras else obb_annotations


def unpack_results(
    result: Union[np.ndarray, Tuple],
    return_confidence: bool,
    return_contours: bool,
    return_stats: bool = False,
) -> Tuple[np.ndarray, Union[List[float], None], Union[List[np.ndarray], None], Optional["ConversionStats"]]:
    """
    Inverse of `pack_results()`: recover (obb_annotations, confidences, contours, stats) from a
    `hbb2obb()` return value, given the same `return_*` flags that were passed to produce it.
    Each extra is None where it was not requested, rather than the caller having to know
    pack_results()'s append order.
    """
    values = list(result) if isinstance(result, tuple) else [result]
    obb_annotations = values.pop(0)
    confidences = values.pop(0) if return_confidence else None
    contours = values.pop(0) if return_contours else None
    stats = values.pop(0) if return_stats else None
    return obb_annotations, confidences, contours, stats


def resolve_confidences(
    conversion_scores: List[float],
    detector_scores: np.ndarray,
    confidence_source: str = "conversion",
    img_path: Path = None,
) -> List[float]:
    """
    Pick the per-OBB confidence score to report, given both available sources.

    Args:
        conversion_scores: Heuristic conversion-quality scores from create_obb_annotations_multi_model()
        detector_scores: Per-HBB detector confidences parsed from the input file, same length as
                         conversion_scores; nan where the input line carried no confidence column
        confidence_source: 'conversion' (default), 'detector', or 'combined' (the product of both)
        img_path: Image being processed, used only to name the file in the fallback warning

    Raises:
        ValueError: If confidence_source is unsupported, or if detector_scores and
                    conversion_scores have different lengths (they must be 1:1, one per HBB)

    Returns:
        List of confidence scores in [0, 1], one per OBB. Where a detector score was requested
        but is missing (nan), the conversion score is used instead and a single warning is printed.
    """
    if confidence_source == "conversion":
        return conversion_scores

    if confidence_source not in ("detector", "combined"):
        raise ValueError(f"Unsupported confidence_source: {confidence_source}")

    if len(detector_scores) != len(conversion_scores):
        raise ValueError(
            f"conversion_scores and detector_scores must be the same length (one per HBB), got "
            f"{len(conversion_scores)} and {len(detector_scores)}"
        )

    resolved = []
    missing = 0
    for i, conversion in enumerate(conversion_scores):
        detector = float(detector_scores[i])
        if np.isnan(detector):
            # No confidence column on that input line: fall back to the conversion score
            missing += 1
            resolved.append(conversion)
        elif confidence_source == "detector":
            resolved.append(detector)
        else:
            resolved.append(detector * conversion)

    if missing:
        name = img_path.name if img_path is not None else "input"
        print(
            f"Warning: {missing}/{len(conversion_scores)} HBBs for {name} carry no confidence column; "
            f"using the conversion score for those boxes."
        )

    return resolved


def merge_fragment_contours(
    contours: Sequence[np.ndarray], largest: np.ndarray, fragment_ratio: float
) -> List[np.ndarray]:
    """
    The contours to fit the rotated box to: the largest one, plus any other piece holding at
    least ``fragment_ratio`` of its area.

    Closing the mask rejoins fragments that are close enough to bridge; this catches the ones
    that are not, where the occluder is wider than the kernel. Everything here is already
    clipped to the expanded HBB, which is what bounds how far a merge can reach.

    Args:
        contours: All contours found in the mask, in any order
        largest: The largest valid contour, which is always kept
        fragment_ratio: Minimum area of a second piece as a fraction of the largest one's;
                        0 or less keeps the largest contour alone

    Returns:
        The contours to fit together, always beginning with ``largest``.
    """
    if fragment_ratio <= 0:
        return [largest]
    floor = fragment_ratio * cv2.contourArea(largest)
    return [largest] + [c for c in contours if c is not largest and cv2.contourArea(c) >= floor]


def _canonical_corners(corners: np.ndarray) -> List[float]:
    """
    Corners at the precision ``formats.canonicalize`` rounds to.

    Rounding here, once, is what lets every later step start from the same value: absolute and
    normalized labels, and the integer formats derived from either. The added zero turns -0.0 into 0.0.
    """
    return (np.round(np.asarray(corners, dtype=float).reshape(-1), formats.DEFAULT_PRECISION) + 0.0).tolist()


def hbb_corners(box: Sequence[float], float_corners: bool = False) -> List[float]:
    """
    The four corners of a ``label, x1, y1, x2, y2`` box, clockwise from the top left: the fallback
    OBB of a box with no usable mask. Rounded to whole pixels, or with ``float_corners`` to a
    hundredth of one.
    """
    x1, y1, x2, y2 = (float(v) for v in box[1:])
    if float_corners:
        x1, y1, x2, y2 = _canonical_corners([x1, y1, x2, y2])
    else:
        x1, y1, x2, y2 = (int(round(v)) for v in (x1, y1, x2, y2))
    return [x1, y1, x2, y1, x2, y2, x1, y2]


def _crop_to_box(mask: np.ndarray, box: Tuple[int, int, int, int], keep_image_edge: bool = False) -> np.ndarray:
    """
    A copy of the mask holding only what lies inside the box, given as the pixels its edges fall in.

    Those pixels are themselves dropped. Where one is the outermost row or column of the image, the
    box was clipped there and its edge cuts nothing off, so ``keep_image_edge`` keeps it: an object
    the frame cuts off is then fitted up to the last pixel it has. Whole-pixel output does not ask
    for it, which keeps it identical from version to version.
    """
    height, width = mask.shape
    x_min, y_min, x_max, y_max = box
    left, top, right, bottom = x_min + 1, y_min + 1, x_max, y_max
    if keep_image_edge:
        left = 0 if x_min <= 0 else left
        top = 0 if y_min <= 0 else top
        right = width if x_max >= width - 1 else right
        bottom = height if y_max >= height - 1 else bottom
    else:
        right, bottom = min(width - 1, right), min(height - 1, bottom)

    cropped = np.zeros_like(mask)
    cropped[top:bottom, left:right] = mask[top:bottom, left:right]
    return cropped


class _MaskFit(NamedTuple):
    """What ``_fit_mask`` found: the last three are None, None and 0.0 when no contour is valid."""

    mask: np.ndarray
    contour: Optional[np.ndarray]
    corners: Optional[Sequence[float]]
    rectangularity: float


def _fit_mask(
    mask: np.ndarray,
    box_area: float,
    opening_kernel_percentage: float,
    fragment_ratio: float,
    float_corners: bool = False,
) -> _MaskFit:
    """
    Clean one object's mask and fit a rotated box to it: the part of the conversion that is the
    same whether the mask came from a prompted box or from somewhere else.

    Args:
        mask: Boolean mask of one object
        box_area: Area of the box the object is expected to fill, which a contour is judged against
        opening_kernel_percentage: See ``apply_morphological_opening``
        fragment_ratio: See ``merge_fragment_contours``
        float_corners: Keep the corners to a hundredth of a pixel, measured from the image edge,
                     rather than as whole pixel indices
    """
    # Opening trims thin protrusions, closing rejoins a fragmented vehicle; the sign picks one.
    # This runs before the largest contour is taken, which is the only point at which a mask
    # broken into pieces can still be repaired.
    mask = apply_morphological_opening(mask, opening_kernel_percentage)

    # Find contours and keep the valid ones based on shape heuristics
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid_contours = [c for c in contours if is_valid_contour(c, hbb_area=box_area)]
    if not valid_contours:
        return _MaskFit(mask, None, None, 0.0)

    # Choose largest valid contour, then take back any piece of the object the occluder
    # separated from it. The stored contour is the largest one untouched whenever nothing is
    # merged, so a single-piece mask writes exactly the polygon it always did; where pieces
    # are fitted together it is their convex hull, whose minAreaRect is the same box.
    largest = max(valid_contours, key=cv2.contourArea)
    parts = merge_fragment_contours(contours, largest, fragment_ratio)
    fitted_contour = cv2.convexHull(np.vstack(parts)) if len(parts) > 1 else largest

    # Compute OBB
    rect = cv2.minAreaRect(fitted_contour)
    box_points = cv2.boxPoints(rect).flatten()
    corners = _canonical_corners(box_points + PIXEL_CENTER) if float_corners else box_points.astype(np.int32)

    # Rectangularity: contour area over the min-area rotated rect area, clipped to [0, 1].
    # The area is the pieces' own, not the hull's, so bridging a gap cannot raise the score.
    rect_area = rect[1][0] * rect[1][1]
    mask_area = sum(cv2.contourArea(c) for c in parts)
    rectangularity = min(mask_area / rect_area, 1.0) if rect_area > 0 else 0.0
    return _MaskFit(mask, fitted_contour, corners, rectangularity)


def _binary_mask(mask: np.ndarray, index: int) -> np.ndarray:
    """
    One input mask as a boolean array, refusing what is not a single object's binary mask.

    A probability map or an image of instance ids is non-zero almost everywhere it matters, so
    taking every non-zero pixel as foreground would fit a box to it without complaint.
    """
    mask = np.asarray(mask)
    if mask.ndim != 2:
        raise ValueError(f"mask {index} has shape {mask.shape}; expected one (height, width) array per object")
    if mask.dtype == bool:
        return mask
    foreground = mask != 0
    values = mask[foreground]
    if values.size and (values[0] < 0 or (values != values[0]).any()):
        raise ValueError(
            f"mask {index} is not binary: expected zero and one positive value. Threshold a probability "
            "map, and split an image of instance ids into one mask per object"
        )
    return foreground


def masks_to_obbs(
    masks: Union[np.ndarray, Sequence[np.ndarray]],
    labels: Optional[Sequence[int]] = None,
    confidences: Optional[Sequence[float]] = None,
    opening_kernel_percentage: float = 0.15,
    fragment_ratio: float = DEFAULT_FRAGMENT_RATIO,
    confidence_source: str = "conversion",
    float_corners: bool = False,
) -> MaskConversion:
    """
    Fit an OBB to each binary mask, with the mask cleaning ``hbb2obb()`` applies to SAM's masks.

    No model runs and no HBB is needed, so the masks can come from anywhere: a mask-labelled
    dataset, a text-prompted segmenter, another tool. Each mask is opened or closed, its largest
    valid contour is taken together with the fragments that belong to it, and the minimum-area
    rotated rectangle is fitted to them.

    The box of a mask is its upright bounding box, and stands in for the HBB: a contour is valid
    when it holds at least a tenth of that box's area, and the box is the fallback, with a
    conversion score of 0.0, when no contour is valid. A mask whose foreground is empty, or a
    single row or column of pixels, has no box and gives no row.

    Args:
        masks: One ``(height, width)`` mask per object, as a list or an ``(N, height, width)``
                     array. Boolean, or zero and one positive value such as 1 or 255
        labels: Class ID of each mask (default: 0 for all)
        confidences: Score of each mask, such as the segmenter's own
        opening_kernel_percentage: Fraction of the mask's smaller dimension used as the
                     morphological kernel. Positive opens (removes thin protrusions), negative
                     closes (fills holes, rejoins fragments), 0 disables it
        fragment_ratio: Minimum area, as a fraction of the largest mask piece's, for another
                     piece to be fitted together with it rather than discarded; 0 fits the
                     largest piece alone
        confidence_source: Which score the result carries: 'conversion' (how tightly the OBB wraps
                     the mask), 'detector' (the one passed in ``confidences``), or 'combined'
                     (their product)
        float_corners: If True, keep the corners to a hundredth of a pixel, measured from the image
                     edge, and return a float array; by default they are whole pixel indices

    Returns:
        A ``MaskConversion`` with the OBBs, their confidences and contours, and the index of the
        mask behind each row.

    Raises:
        ValueError: If a mask is not two-dimensional or not binary, if ``labels`` or
                    ``confidences`` does not hold one value per mask, or if ``confidence_source``
                    is unsupported or needs ``confidences`` that were not given.
    """
    for name, values in (("labels", labels), ("confidences", confidences)):
        if values is not None and len(values) != len(masks):
            raise ValueError(f"{name} must hold one value per mask, got {len(values)} for {len(masks)} masks")
    if confidence_source in ("detector", "combined") and confidences is None:
        raise ValueError(f"confidence_source '{confidence_source}' needs confidences")

    obbs, scores, contours, indices = [], [], [], []
    for index, given_mask in enumerate(masks):
        mask = _binary_mask(given_mask, index)
        x, y, width, height = cv2.boundingRect(mask.astype(np.uint8))
        if width < 2 or height < 2:
            continue

        label = int(labels[index]) if labels is not None else 0
        # Pixel indices, as contour points are, so a box of w pixels spans w - 1
        x_max, y_max = x + width - 1, y + height - 1
        box_area = (x_max - x) * (y_max - y)
        fit = _fit_mask(mask, box_area, opening_kernel_percentage, fragment_ratio, float_corners)
        if fit.contour is not None:
            corners = fit.corners
        elif float_corners:
            # From the image edge the pixels x to x_max span x to x_max + 1
            corners = hbb_corners([label, x, y, x + width, y + height], float_corners)
        else:
            corners = hbb_corners([label, x, y, x_max, y_max])
        obbs.append([label, *corners])
        scores.append(float(fit.rectangularity))
        contours.append(fit.contour)
        indices.append(index)

    given = np.array([confidences[i] for i in indices], dtype=float) if confidences is not None else np.array([])
    return MaskConversion(
        obbs=np.array(obbs) if obbs else np.empty((0, 9)),
        confidences=resolve_confidences(scores, given, confidence_source),
        contours=contours,
        indices=np.array(indices, dtype=int),
    )


def create_obb_annotations_multi_model(
    hbb_boxes: np.ndarray,
    masks_all_models: List[np.ndarray],
    opening_kernel_percentage: float,
    fragment_ratio: float = DEFAULT_FRAGMENT_RATIO,
    keep_masks: bool = True,
    fallback_boxes: Optional[np.ndarray] = None,
    float_corners: bool = False,
) -> Tuple[np.ndarray, List[np.ndarray], List[np.ndarray], List[float]]:
    """
    Convert segmentation masks from multiple SAM models inside the HBBs to OBB annotations
    using majority voting for mask aggregation, and return the aggregated masks, contours,
    and a per-OBB confidence score.

    The confidence is a heuristic quality score in [0, 1]: fallback boxes (where no usable
    mask/contour was found and the original HBB is emitted) score 0.0, while genuine OBBs
    score ``rectangularity * consensus`` where ``rectangularity`` measures how tightly the
    fitted rotated box wraps the segmented mask and ``consensus`` measures agreement across
    the SAM model ensemble (1.0 for a single model).

    Args:
        hbb_boxes: HBB annotations as numpy array
        masks_all_models: List of masks from different SAM models
        opening_kernel_percentage: Fraction of mask size for the morphological kernel; positive opens,
                     negative closes, 0 disables it
        fragment_ratio: Minimum area, as a fraction of the largest contour's, for a second mask
                     piece to be fitted together with it; 0 or less fits the largest alone
        keep_masks: Keep the aggregated mask of every object in the returned list. Only the
                     visualization reads them, and each one is a full-frame boolean array, so a
                     caller that will not draw them passes False and gets None in their place
        fallback_boxes: The HBBs as read, before scaling, row for row with ``hbb_boxes``. A box
                     with no usable mask is emitted as its row here, rounded to whole pixels;
                     without it, as its row of ``hbb_boxes``
        float_corners: Keep every corner, a fallback's included, to a hundredth of a pixel,
                     measured from the image edge, rather than to whole ones, and keep the
                     outermost pixels of the image in the mask of a box that reaches them

    Returns:
        Tuple containing:
        - List of OBB annotations
        - List of aggregated and HBB-cropped masks, or of None where keep_masks is False
        - List of contours
        - List of per-OBB confidence scores in [0, 1]
    """
    obb_annotations = []
    aggregated_masks = []
    contours = []
    confidences = []

    if fallback_boxes is None:
        fallback_boxes = hbb_boxes

    for hbb_box, fallback_box in zip(hbb_boxes, fallback_boxes):
        label, xmin, ymin, xmax, ymax = hbb_box
        fallback_points = hbb_corners(fallback_box, float_corners)

        # Convert to integers for mask indexing
        x_min, y_min = max(0, int(xmin)), max(0, int(ymin))
        x_max, y_max = int(xmax), int(ymax)

        # Find the best mask for each model
        best_hbb_masks = []

        for masks in masks_all_models:
            # Find the mask with maximum overlap with the bounding box
            best_model_mask = None
            max_overlap = 0

            for mask in masks:
                # Calculate overlap between mask and bounding box
                overlap = mask[y_min : y_max + 1, x_min : x_max + 1].sum()
                if overlap > max_overlap:
                    # Referenced, not copied: nothing below writes through it. The aggregation
                    # stacks and sums into fresh arrays, the union reduces into one, and the
                    # crop works on a copy of its own. A copy here is a full frame of bool per
                    # candidate that improves on the running best, for every box in the frame.
                    best_model_mask = mask
                    max_overlap = overlap

            # If a valid mask was found, add it to the list
            if best_model_mask is not None and max_overlap > 0:
                best_hbb_masks.append(best_model_mask)

        # If no valid masks were found, emit the HBB as read (fallback -> zero confidence)
        if not best_hbb_masks:
            obb_annotations.append([int(label), *fallback_points])
            aggregated_masks.append(None)
            contours.append(None)
            confidences.append(0.0)
            continue

        # Aggregate masks using majority voting
        aggregated_hbb_mask = aggregate_masks_by_majority_vote(best_hbb_masks)

        # Crop mask to bounding box
        aggregated_hbb_mask_cropped = _crop_to_box(
            aggregated_hbb_mask, (x_min, y_min, x_max, y_max), keep_image_edge=float_corners
        )

        # Clean the mask and fit the rotated box to what is left of it
        fit = _fit_mask(
            aggregated_hbb_mask_cropped,
            (xmax - xmin) * (ymax - ymin),
            opening_kernel_percentage,
            fragment_ratio,
            float_corners,
        )
        aggregated_masks.append(fit.mask if keep_masks else None)
        contours.append(fit.contour)

        # Fall back to the HBB as read if no valid contours were found (fallback -> zero confidence)
        if fit.contour is None:
            obb_annotations.append([int(label), *fallback_points])
            confidences.append(0.0)
            continue

        obb_annotations.append([int(label), *fit.corners])

        # Confidence = rectangularity (fit of the rotated box to the mask) * ensemble consensus.
        # Consensus: fraction of the per-model union that survived the majority vote (1.0 for one model).
        union_mask = np.logical_or.reduce(best_hbb_masks)
        union_sum = union_mask.sum()
        consensus = aggregated_hbb_mask.sum() / union_sum if union_sum > 0 else 0.0
        confidences.append(float(fit.rectangularity * consensus))

    return (np.array(obb_annotations) if obb_annotations else np.array([]), aggregated_masks, contours, confidences)


def scale_bounding_boxes(
    annotations: Annotations, factors: Union[float, Tuple[float, float], List[float]]
) -> np.ndarray:
    """
    Scale bounding boxes according to specified factors while ensuring they stay within image dimensions.

    Args:
        annotations: Annotations object containing bounding boxes and image dimensions
        factors: Scale factor(s).
                If a single value, both dimensions are scaled by the same factor.
                If two values, the first applies to the shorter side and the second to the longer side.

    Returns:
        Scaled bounding boxes
    """
    boxes = annotations.hbb_xyxy
    width, height = annotations.img_shape

    # Convert factors to a tuple with two values
    if isinstance(factors, (list, tuple)):
        if len(factors) > 2:
            short_factor, long_factor = factors[0], factors[1]
            print(f"Warning: More than two scale factors provided. Using the first two: {short_factor}, {long_factor}")
        elif len(factors) == 2:
            short_factor, long_factor = factors[0], factors[1]
        elif len(factors) == 1:
            short_factor = long_factor = factors[0]
        else:
            short_factor = long_factor = 0.05
    else:
        short_factor = long_factor = float(factors)

    scaled_bounding_boxes = []
    for box in boxes:
        label, x1, y1, x2, y2 = box
        w = x2 - x1
        h = y2 - y1

        # Determine which factor to use for each dimension
        if w < h:
            w_factor, h_factor = short_factor, long_factor
        else:
            w_factor, h_factor = long_factor, short_factor

        # Apply the appropriate factors to each side
        x1 = max(0, x1 - w * w_factor)
        y1 = max(0, y1 - h * h_factor)
        x2 = min(width - 1, x2 + w * w_factor)
        y2 = min(height - 1, y2 + h * h_factor)

        scaled_bounding_boxes.append([label, x1, y1, x2, y2])

    return np.array(scaled_bounding_boxes)


def aggregate_masks_by_majority_vote(masks: List[np.ndarray]) -> np.ndarray:
    """
    Aggregate multiple masks using majority voting.
    For each pixel, it's kept if it's confirmed by the majority of models.

    Args:
        masks: List of boolean masks to aggregate

    Returns:
        Aggregated boolean mask
    """
    # Stack masks along a new axis
    stacked_masks = np.stack(masks, axis=0)

    # Determine threshold for majority
    threshold = len(masks) // 2 + 1

    # Apply majority voting: sum across models and threshold
    aggregated_mask = np.sum(stacked_masks, axis=0) >= threshold

    return aggregated_mask


def is_valid_contour(
    contour: np.ndarray, hbb_area: float, min_extent: float = 0.2, min_area_ratio: float = 0.1
) -> bool:
    """
    Determine if a given contour is valid.

    Args:
        contour: Contour to evaluate
        hbb_area: Area of the bounding box used for the SAM prompt
        min_extent: Minimum extent (contour area / bounding rect area)
        min_area_ratio: Minimum ratio of contour area to HBB area

    Returns:
        True if the contour is valid
    """
    if contour is None or len(contour) < 4:
        return False

    contour_area = cv2.contourArea(contour)
    if contour_area < min_area_ratio * hbb_area:
        return False

    w, h = cv2.boundingRect(contour)[2:4]
    rect_area = w * h
    if rect_area == 0:
        return False

    extent = contour_area / rect_area
    if extent < min_extent:
        return False

    return True


def visualize_obb_annotations(
    img: np.ndarray,
    bbox_prompts: np.ndarray,
    aggregated_masks: List[np.ndarray],
    contours: List[np.ndarray],
    obb_annotations: np.ndarray,
    viz_dir: Path,
    img_path: Path,
    show_hbb: bool = True,
    show_masks: bool = True,
    show_segments: bool = True,
    show_obb: bool = True,
    show_labels: bool = True,
    confidences: List[float] = None,
    show_confidence: bool = False,
):
    """
    Visualize HBB, OBB, and segmentation masks on the image based on visualization flags.

    When confidences are provided, OBB polygons are colored on a green->red gradient by
    score (fallback boxes score 0.0 and appear red); otherwise the default cyan is used.
    """
    # Draw HBBs if enabled
    if show_hbb:
        for hbb in bbox_prompts:
            _, x1, y1, x2, y2 = hbb
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (255, 0, 0), 2)

    # Draw segmentation masks if enabled
    if show_masks and aggregated_masks:
        for mask in aggregated_masks:
            if mask is not None:
                green_mask = np.zeros_like(img)
                green_mask[:, :, 1] = 255 * mask.astype(np.uint8)
                img = cv2.addWeighted(img, 1, green_mask, 0.5, 0)

    # Draw segmentation contours if enabled
    if show_segments and contours:
        for segment in contours:
            if segment is not None:
                cv2.drawContours(img, [segment], 0, (0, 0, 255), 2)

    # Draw OBBs, class labels, and/or confidence scores if enabled
    if show_obb or show_labels or show_confidence:
        for i, obb in enumerate(obb_annotations):
            label, x1, y1, x2, y2, x3, y3, x4, y4 = obb

            # Color OBBs by confidence (green=high -> red=low/fallback) when scores are available,
            # otherwise use the default cyan.
            if confidences is not None and i < len(confidences):
                c = max(0.0, min(1.0, confidences[i]))
                obb_color = (0, int(255 * c), int(255 * (1 - c)))
            else:
                obb_color = (0, 255, 255)

            # Draw OBB polygons
            if show_obb:
                cv2.polylines(img, [np.array([[x1, y1], [x2, y2], [x3, y3], [x4, y4]], np.int32)], True, obb_color, 3)

            # Compose the text overlay from the class label and/or the confidence score. The two are
            # independent: show_labels controls only the class id, show_confidence only the score.
            text_parts = []
            if show_labels:
                text_parts.append(str(int(label)))
            if show_confidence and confidences is not None and i < len(confidences):
                text_parts.append(f"{confidences[i]:.2f}")

            if text_parts:
                text = " ".join(text_parts)
                text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]

                # Ensure text is inside the image
                text_x = max(int(x1), 5)
                text_y = max(int(y1), text_size[1] + 5)

                # Add background rectangle
                cv2.rectangle(
                    img,
                    (text_x - 2, text_y - text_size[1] - 2),
                    (text_x + text_size[0] + 2, text_y + 2),
                    obb_color,
                    -1,
                )
                cv2.putText(img, text, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)

    viz_dir = resolve_output_dir(viz_dir, img_path, "labels_obb")

    cv2.imwrite(str(viz_dir / img_path.name), img)
    print(f"Saved image with OBB annotations: {viz_dir / img_path.name}")


def resolve_output_dir(output_dir: Path, img_path: Path, default_subdir: str) -> Path:
    """
    Resolve the directory a per-image annotation/visualization file should be saved to, creating
    it if needed. Defaults to ``img_path.parent.parent / default_subdir`` when ``output_dir`` is
    None, the convention shared by all of hbb2obb's output writers.
    """
    if output_dir is None:
        output_dir = img_path.parent.parent / default_subdir
    output_dir.mkdir(exist_ok=True, parents=True)
    return output_dir


def _trim(value: float, precision: int) -> str:
    """Format a coordinate at the given precision without trailing zeros ('12.50' -> '12.5')."""
    text = f"{value:.{precision}f}"
    return text.rstrip("0").rstrip(".") if "." in text else text


def coordinate_fields(
    coords: Sequence[float],
    normalize: bool = False,
    img_shape: Tuple[int, int] = None,
    precision: int = DEFAULT_NORMALIZED_PRECISION,
) -> str:
    """
    Format one object's coordinates, alternating x and y, as the body of a YOLO label line.

    The single place the conversion's output convention is decided, shared by the OBB and polygon
    writers so a run cannot end up with one normalized and the other not.

    Absolute output is written to a hundredth of a pixel without trailing zeros, so corners that
    are whole pixels, which they are unless ``float_corners`` was asked for, read as integers.
    Normalized output divides each coordinate by the frame dimension it belongs to, which is what
    Ultralytics reads.

    Args:
        coords: Flat sequence of alternating x, y values
        normalize: Write coordinates relative to the frame size instead of in pixels
        img_shape: (width, height) of the frame, required when ``normalize`` is set
        precision: Decimal places for normalized output; ignored for absolute output
    """
    if not normalize:
        return " ".join(_trim(v, formats.DEFAULT_PRECISION) for v in coords)
    if not img_shape:
        raise ValueError("img_shape is required to write normalized coordinates")
    width, height = img_shape
    return " ".join(_trim(v / (width if i % 2 == 0 else height), precision) for i, v in enumerate(coords))


def format_annotation_line(fields: str, confidences: List[float], i: int) -> str:
    """
    Append the per-object confidence score to an annotation line when ``confidences`` is
    provided, as the trailing field written by both ``save_obb_annotations`` and
    ``save_polygon_annotations``.
    """
    if confidences is not None:
        fields += f" {confidences[i]:.4f}"
    return fields


def save_obb_annotations(
    obb_annotations: np.ndarray,
    obb_dir: Path,
    img_path: Path,
    confidences: List[float] = None,
    normalize: bool = False,
    img_shape: Tuple[int, int] = None,
    precision: int = DEFAULT_NORMALIZED_PRECISION,
):
    """
    Save OBB annotations to a text file.

    Each line is ``class x1 y1 x2 y2 x3 y3 x4 y4``, in absolute pixels unless ``normalize`` is
    set, in which case the eight coordinates are relative to the frame and Ultralytics reads the
    file unchanged. When ``confidences`` is provided, a 10th field with the per-OBB confidence
    score is appended (``... x4 y4 conf``).
    """
    obb_dir = resolve_output_dir(obb_dir, img_path, "labels_obb")
    save_filepath = obb_dir / (img_path.stem + ".txt")

    with open(save_filepath, "w", encoding="utf-8") as f:
        for i, obb in enumerate(obb_annotations):
            line = f"{int(obb[0])} " + coordinate_fields(obb[1:], normalize, img_shape, precision)
            f.write(format_annotation_line(line, confidences, i) + "\n")


def save_confidence_annotations(confidences: List[float], confidence_dir: Path, img_path: Path) -> None:
    """
    Save the per-object confidence scores to their own file, one score per line.

    Row-aligned with the OBB file for the same image: line i of both describes the same object.
    This is the alternative to the 10th column ``save_obb_annotations`` writes, for annotation
    sets whose label files have to stay strictly standard. Ultralytics, for one, rejects a 10th
    column on a YOLO OBB label, so a release that wants both a usable label file and a per-box
    score has to put the score somewhere else.
    """
    confidence_dir = resolve_output_dir(confidence_dir, img_path, "labels_confidence")
    with open(confidence_dir / (img_path.stem + ".txt"), "w", encoding="utf-8") as f:
        for score in confidences:
            f.write(f"{score:.4f}\n")


def save_polygon_annotations(
    contours: List[np.ndarray],
    obb_annotations: np.ndarray,
    polygon_dir: Path,
    img_path: Path,
    confidences: List[float] = None,
    simplify_epsilon: float = 0.0,
    normalize: bool = False,
    img_shape: Tuple[int, int] = None,
    precision: int = DEFAULT_NORMALIZED_PRECISION,
    float_corners: bool = False,
) -> None:
    """
    Save the segmentation polygons to a text file, as a tighter alternative to the OBBs.

    Each line is ``class x1 y1 x2 y2 ... xN yN``, the corners in absolute pixel coordinates,
    the same convention ``save_obb_annotations`` uses. When ``confidences`` is provided, the
    per-object score is appended as a final field, exactly as the OBB writer does.

    Row alignment is guaranteed: the file holds exactly one line per OBB, in the same order,
    so line i here and line i of the OBB file for the same image describe the same object.
    Objects that fell back to the HBB (no usable mask, contour ``None``) are written as the
    four corners of their OBB row rather than skipped, which makes a fallback recognizable
    as a four-point polygon identical to its OBB line.

    Args:
        contours: Per-object contours from hbb2obb(..., return_contours=True), None for fallbacks
        obb_annotations: Matching OBB annotations, supplying the class label and the fallback corners
        polygon_dir: Directory to save the polygon annotations
        img_path: Image the annotations belong to, used to derive the output file name
        confidences: Per-object confidence scores, written as a trailing field
        simplify_epsilon: If > 0, simplify each contour with cv2.approxPolyDP using an epsilon of
                     this fraction of the contour perimeter (cv2.arcLength), so one value behaves
                     consistently across object sizes; 0.005 to 0.02 are typical. The default 0
                     writes the raw contour. Fallback rectangles are never simplified.
        normalize: Write coordinates relative to the frame size instead of in pixels. Follows the
                     OBB file it sits beside, so one directory never mixes the two conventions.
        img_shape: (width, height) of the frame, required when ``normalize`` is set
        precision: Decimal places for normalized output; ignored for absolute output
        float_corners: Set where the OBBs were made with ``float_corners``: the contour points are
                     then measured from the image edge, as those corners are, rather than written
                     as pixel indices
    """
    if contours is None or len(contours) != len(obb_annotations):
        raise ValueError(
            f"Expected one contour per OBB, got {len(contours) if contours is not None else None} "
            f"contours for {len(obb_annotations)} OBBs"
        )

    polygon_dir = resolve_output_dir(polygon_dir, img_path, "labels_polygon")
    save_filepath = polygon_dir / (img_path.stem + ".txt")

    with open(save_filepath, "w", encoding="utf-8") as f:
        for i, obb in enumerate(obb_annotations):
            if contours[i] is None:
                # Fallback: reuse the OBB corners so both files stay in agreement. Left at full
                # precision, since coordinate_fields is what rounds, and rounding here first would
                # put the normalized polygon a pixel off its own OBB.
                points = np.asarray(obb[1:], dtype=np.float64).reshape(-1, 2)
            else:
                points = simplify_contour(contours[i], simplify_epsilon)
                if float_corners:
                    points = points + PIXEL_CENTER
            line = f"{int(obb[0])} " + coordinate_fields(
                np.asarray(points).reshape(-1), normalize, img_shape, precision
            )
            f.write(format_annotation_line(line, confidences, i) + "\n")


def simplify_contour(contour: np.ndarray, epsilon: float) -> np.ndarray:
    """
    Reduce a contour to fewer vertices using the Douglas-Peucker algorithm.

    Args:
        contour: Contour as returned by cv2.findContours
        epsilon: Approximation accuracy as a fraction of the contour perimeter (cv2.arcLength),
                 not an absolute pixel distance. Values <= 0 leave the contour untouched.

    Returns:
        The contour points as an (N, 2) array, left unsimplified if the simplification would
        leave fewer than three points.
    """
    points = contour.reshape(-1, 2)
    if epsilon <= 0:
        return points

    simplified = cv2.approxPolyDP(contour, epsilon * cv2.arcLength(contour, True), True).reshape(-1, 2)
    return simplified if len(simplified) >= 3 else points


def apply_morphological_opening(mask: np.ndarray, kernel_percentage: float) -> np.ndarray:
    """
    Applies a morphological opening or closing to a boolean mask.

    The sign of ``kernel_percentage`` selects the operation and its magnitude sets the kernel
    size, so one axis covers both directions and zero is the "off" point in the middle.

    **Positive is an opening** (erode, then dilate), which removes thin protrusions and small
    specks. It can only take pixels away, so it tightens a mask that has bled into the road or
    into a neighbouring vehicle.

    **Negative is a closing** (dilate, then erode), which fills holes and joins fragments. It can
    only add pixels. That matters here because the caller keeps the *largest contour only*: a
    vehicle split in two by windscreen glare, a roof-colour break or an occluding pole loses the
    smaller piece for good, and a closing is the only step in the pipeline that can put the two
    back together before that choice is made. Its risk is the mirror image of opening's: it can
    also reach across a narrow gap to a neighbour, bounded by the clip to the expanded HBB.

    Args:
        mask: The input boolean mask (True for foreground) or None.
        kernel_percentage: Fraction of the mask's smaller dimension to use as kernel size.
                        Positive opens, negative closes, and 0 returns the mask unchanged, as
                        does a None or empty mask.

    Returns:
        The processed boolean mask, or None if the input was None.
    """
    # Return immediately if morphology is disabled or the mask is invalid/None
    if kernel_percentage == 0 or mask is None or mask.size == 0 or not mask.any():
        return mask

    # Ensure mask is boolean before converting to uint8
    if mask.dtype != bool:
        mask = mask.astype(bool)

    # Calculate kernel size as a percentage of the smaller dimension of the bounding box
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return mask

    # Get the bounding box of the largest contour
    w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))[2:4]

    # Calculate the smaller dimension of the bounding box
    smaller_dim = min(w, h)

    # Calculate the kernel size from the magnitude; the sign chose the operation, not the size
    kernel_size = max(1, int(smaller_dim * abs(kernel_percentage)))

    # Ensure kernel size is odd
    kernel_size = kernel_size + 1 if kernel_size % 2 == 0 else kernel_size

    # Ensure kernel size is at least 3x3
    kernel_size = max(3, kernel_size)

    # Create the kernel
    kernel = np.ones((kernel_size, kernel_size), np.uint8)

    # Convert boolean mask to uint8 (0 and 255) for OpenCV function
    mask_uint8 = mask.astype(np.uint8) * 255

    # Apply the operation the sign selected
    operation = cv2.MORPH_OPEN if kernel_percentage > 0 else cv2.MORPH_CLOSE
    opened_mask_uint8 = cv2.morphologyEx(mask_uint8, operation, kernel)

    # Convert back to boolean mask
    processed_mask = opened_mask_uint8 > 0

    return processed_mask
