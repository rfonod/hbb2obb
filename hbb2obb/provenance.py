# -*- coding: utf-8 -*-
# Author: Robert Fonod (robert.fonod@ieee.org)

"""
Provenance records for annotations and benchmarks.

A PROVENANCE file says exactly how a set of annotations, or a set of numbers, was produced:
the command that reproduces it, the versions of hbb2obb and everything it depends on, and the
SHA-256 of every checkpoint that ran. The conversion is deterministic given the same inputs,
the same checkpoints and the same library versions, so this file is what turns "these are the
annotations" into "these are the annotations and here is how to get them again".

Checkpoint hashes matter more than they look. Ultralytics resolves a bare model name by
downloading it on first use, and the file behind a given name can change between asset
releases, so recording the name alone does not pin the model that actually ran.

The same argument applies to the code. A commit hash is a *history* identifier, and history
is mutable: a branch can be squashed, rebased or deleted long after a run, and a dirty tree
never had a commit describing it in the first place. So the code is pinned three ways here:
the released version (``pip install hbb2obb==X.Y.Z``), the commit and ``git describe`` when
there is a checkout, and a SHA-256 over the package source, which is computed from the bytes
that ran and therefore survives everything done to the history afterwards.

The settings recorded here come from the run that happened, not from arguments repeated by
hand, which is why this is a module the commands call rather than a script run afterwards:
``hbb2obb --save_provenance``, ``hbb2obb-detect --save_provenance``, and every
``hbb2obb-optimize`` sweep.
"""

from __future__ import annotations

import hashlib
import platform
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

from hbb2obb.__version__ import __version__

DEPENDENCIES = ("ultralytics", "torch", "torchvision", "opencv-python", "numpy", "shapely", "matplotlib", "PyYAML")
IMAGE_PATTERNS = ("*.[jJ][pP][gG]", "*.[jJ][pP][eE][gG]", "*.[pP][nN][gG]", "*.[bB][mM][pP]")
RULE = "-" * 78
PACKAGE_ROOT = Path(__file__).resolve().parent


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    """SHA-256 of a file, read in chunks so a 1 GB checkpoint does not land in memory."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def sha256_of_set(directory: Optional[Path], pattern: str = "*.txt") -> str:
    """
    One hash over a whole annotation set: the sorted file names and their contents.

    A benchmark number means nothing without the labels it was measured against, and those
    labels are a directory rather than a file. Hashing the names as well as the contents means
    a renamed or removed frame changes the hash, not just an edited box.
    """
    if directory is None or not directory.is_dir():
        return "directory not found"
    h = hashlib.sha256()
    files = sorted(directory.glob(pattern), key=lambda p: p.name)
    if not files:
        return "no files matched"
    for path in files:
        h.update(path.name.encode("utf-8"))
        h.update(path.read_bytes())
    return f"{h.hexdigest()}  ({len(files)} files)"


def package_version(name: str) -> str:
    try:
        return version(name)
    except PackageNotFoundError:
        return "not installed"


def source_digest(package_root: Path = PACKAGE_ROOT) -> str:
    """
    One SHA-256 over the package's own source files, names included.

    This is the code identifier that survives what a commit hash does not. A branch can be
    squashed, rebased or deleted after the run it describes, and an uncommitted tree has no
    commit at all, but the bytes that ran are still the bytes that ran. Anyone holding a copy
    of hbb2obb can recompute this and see whether they have the same code.
    """
    files = sorted(package_root.rglob("*.py"), key=lambda p: str(p.relative_to(package_root)))
    if not files:
        return "no source files found"
    h = hashlib.sha256()
    for path in files:
        h.update(str(path.relative_to(package_root)).encode("utf-8"))
        h.update(path.read_bytes())
    return f"{h.hexdigest()}  ({len(files)} files)"


def git_state(repo: Optional[Path] = None, package_root: Path = PACKAGE_ROOT) -> dict:
    """
    Commit, ``git describe``, and whether the package source differs from that commit.

    A wheel installed from PyPI has no checkout, and that is not an error.

    A commit is reported only when the repository actually **tracks** the package source. Asking
    git from the package directory alone is not enough: a wheel installed into a virtual
    environment inside somebody else's checkout resolves to *that* repository, whose HEAD would
    then be reported as hbb2obb's commit, and since the environment is ignored there, as matching
    it. An installed copy is untracked wherever it sits, so it reads as no checkout, which is true.

    ``dirty`` counts modified paths **under the package directory only**, not across the whole
    repository. The question this line answers is "can a reader check out this commit and get
    the code that ran", and output written by the run itself cannot change that answer: a sweep
    writing its results into the repository would otherwise mark its own record as untrustworthy
    while the code behind it sat clean and committed.
    """
    repo = Path(repo) if repo is not None else package_root.parent
    no_checkout = {"commit": None, "describe": None, "dirty": None}

    def git(*args: str) -> Optional[str]:
        try:
            done = subprocess.run(
                ["git", "-C", str(repo), *args], capture_output=True, text=True, timeout=10, check=False
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return done.stdout.strip() if done.returncode == 0 else None

    commit = git("rev-parse", "HEAD")
    if commit is None or not git("ls-files", "--", str(package_root)):
        return no_checkout
    status = git("status", "--porcelain", "--", str(package_root))
    dirty = None if status is None else len([line for line in status.splitlines() if line.strip()])
    # No --dirty here: that flag is repository-wide and would contradict the package-scoped
    # answer above every time a sweep wrote its results back into the repository.
    return {"commit": commit, "describe": git("describe", "--tags", "--always"), "dirty": dirty}


def resolve_model(name: str, models_dir: Optional[Path] = None) -> Path:
    """Where a checkpoint lives, per the one formula converter.load_sam_model itself resolves it by."""
    from hbb2obb.converter import sam_checkpoint_path

    return sam_checkpoint_path(name, models_dir)


def count(directory: Optional[Path], pattern: str) -> str:
    if directory is None or not directory.is_dir():
        return "directory not found"
    return str(len(list(directory.glob(pattern))))


def count_images(directory: Optional[Path]) -> Optional[int]:
    if directory is None or not directory.is_dir():
        return None
    return sum(len(list(directory.glob(p))) for p in IMAGE_PATTERNS)


def checkpoint_section(
    names: Sequence[str], models_dir: Optional[Path] = None, title: str = "SAM checkpoints"
) -> Tuple[List[str], bool]:
    """List each checkpoint with its size and hash. Returns the lines and whether any was missing."""
    lines = ["", title, RULE]
    missing = False
    for name in names:
        path = resolve_model(name, models_dir)
        lines.append(f"{name}")
        if path.is_file():
            lines.append(f"    path   : {path}")
            lines.append(f"    size   : {path.stat().st_size} bytes")
            lines.append(f"    sha256 : {sha256(path)}")
        else:
            missing = True
            lines.append(f"    MISSING: {path} does not exist, so no hash could be recorded")
    return lines, missing


def environment_section() -> List[str]:
    lines = [
        "",
        "Environment",
        RULE,
        f"python         : {sys.version.split()[0]}",
        f"platform       : {platform.platform()}",
        f"machine        : {platform.machine()}",
    ]
    for dep in DEPENDENCIES:
        lines.append(f"{dep:<15}: {package_version(dep)}")
    return lines


def header(title: str) -> List[str]:
    """Title plus the code state: the four lines that say which hbb2obb produced this file."""
    lines = [
        title,
        "=" * 78,
        "",
        f"Written        : {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}",
        f"hbb2obb        : {__version__}",
        f"source sha256  : {source_digest()}",
    ]
    git = git_state()
    if git["commit"] is None:
        lines.append("git commit     : not a git checkout")
        return lines
    lines.append(f"git commit     : {git['commit']}")
    if git["describe"]:
        lines.append(f"git describe   : {git['describe']}")
    if git["dirty"]:
        lines.append(f"source state   : MODIFIED, {git['dirty']} path(s) under the package differ")
        lines.append("                 from that commit, so checking it out does not give the code")
        lines.append("                 that ran; only the source sha256 identifies it")
    elif git["dirty"] == 0:
        lines.append("source state   : matches that commit, which can be checked out directly")
    return lines


def _write(out: Path, lines: Iterable[str], missing: bool) -> int:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out}")
    if missing:
        print("Warning: one or more checkpoints were not found; their hashes are absent.", file=sys.stderr)
        return 1
    return 0


REPRODUCIBILITY = [
    "",
    "Reproducibility",
    RULE,
    "Code. Install the version this ran from with",
    f"    pip install hbb2obb=={__version__}",
    "and compare its source sha256 with the one above. That digest is computed from the",
    "package source, so it still matches after a branch has been squashed, rebased or",
    "deleted, which a commit hash does not; use the commit to find the change, the digest",
    "to prove you have the same code.",
    "",
    "Checkpoints. Verify each one against the SHA-256 above before concluding that a",
    "mismatch is a bug in the conversion: ultralytics downloads by name, and the file",
    "behind a name can change between asset releases.",
    "",
    "Determinism. The conversion is deterministic given the same images, the same HBB",
    "inputs, the same checkpoints and the same library versions. SAM inference is not",
    "bit-reproducible across torch builds and hardware, so expect a box or two to move by",
    "a pixel on a different machine.",
]


def confidence_placement(save_confidence: bool, confidence_dir: Optional[str]) -> str:
    """
    Where a run put its per-OBB scores: in the label file, beside it, both, or nowhere.

    ``confidence_dir`` is the flag as it was given, so the empty string means it was passed bare
    and the scores went to the conventional location.
    """
    places = []
    if save_confidence:
        places.append("10th column")
    if confidence_dir is not None:
        places.append(f"side-car {confidence_dir}" if confidence_dir else "side-car (default location)")
    return " and ".join(places) if places else "not written"


def polygon_placement(save_polygon: bool, polygon_dir: Optional[Path], polygon_epsilon: float) -> str:
    """Where a run put its segmentation polygons, and how far it simplified them."""
    if not save_polygon:
        return "not written"
    place = str(polygon_dir) if polygon_dir else "default location"
    return place + (f", epsilon {polygon_epsilon}" if polygon_epsilon else "")


def coordinate_convention(normalize: bool, precision: Optional[int]) -> str:
    """
    The one line that says which convention a set of labels is in, and how finely.

    The decimals belong here because they change the bytes: a set rewritten at a different
    precision is a different set, and a record that omits them does not reproduce it. They are
    absent where the writer has none to give, as the conversion's absolute output is integral
    unless its record says the corners were kept to a fraction of a pixel.
    """
    convention = "normalized to [0, 1]" if normalize else "absolute pixels"
    return convention + (f", {precision} decimals" if precision is not None else "")


def write_conversion_provenance(
    out: Path,
    img_source: Optional[Path],
    hbb_dir: Optional[Path],
    obb_dir: Optional[Path],
    sam_models: Sequence[str],
    imgsz: int,
    scale_factors: Sequence[float],
    opening_kernel_percentage: float,
    fragment_ratio: float,
    confidence_source: str = "conversion",
    model_kwargs: Optional[str] = None,
    device: Optional[str] = None,
    models_dir: Optional[Path] = None,
    notes: Sequence[str] = (),
    normalize: bool = False,
    precision: Optional[int] = None,
    save_confidence: bool = False,
    confidence_dir: Optional[str] = None,
    save_polygon: bool = False,
    polygon_dir: Optional[Path] = None,
    polygon_epsilon: float = 0.0,
    total_boxes: Optional[int] = None,
    fallback_boxes: Optional[int] = None,
    float_corners: bool = False,
) -> int:
    """
    Record the settings an `hbb2obb` conversion actually ran with.

    ``total_boxes`` and ``fallback_boxes`` are the one thing here the run measured rather than
    was told: how many boxes came out, and how many of them are the source HBB emitted unchanged
    because no usable mask was found. A release has to quote that number, and recovering it
    afterwards means reading every confidence side-car and knowing that a 0.0 means a fallback.
    Both absent writes the block exactly as it was before they existed; neither is ever
    back-filled by anything but the run that produced the labels.
    """
    command = ["hbb2obb", str(img_source) if img_source else "<img_source>"]
    if hbb_dir:
        command += ["--hbb_dir", str(hbb_dir)]
    if obb_dir:
        command += ["--obb_dir", str(obb_dir)]
    command += ["--sam_models", *sam_models]
    command += ["--imgsz", str(imgsz)]
    command += ["--scale_factors", *[str(s) for s in scale_factors]]
    command += ["--opening_kernel_percentage", str(opening_kernel_percentage)]
    command += ["--fragment_ratio", str(fragment_ratio)]
    if confidence_source != "conversion":
        command += ["--confidence_source", confidence_source]
    if save_confidence:
        command += ["--save_confidence"]
    if confidence_dir is not None:
        command += ["--confidence_dir"] + ([str(confidence_dir)] if confidence_dir else [])
    if save_polygon:
        command += ["--save_polygon"]
        if polygon_dir:
            command += ["--polygon_dir", str(polygon_dir)]
        if polygon_epsilon:
            command += ["--polygon_epsilon", str(polygon_epsilon)]
    if normalize:
        command += ["--normalize"]
        if precision is not None:
            command += ["--precision", str(precision)]
    if float_corners:
        command += ["--float_corners"]
    if device:
        command += ["--device", device]
    if model_kwargs:
        command += ["--model_kwargs", model_kwargs]

    lines = header("HBB2OBB conversion provenance")
    lines += [
        "",
        "Command that reproduces these annotations",
        RULE,
        shlex.join(command),
        "",
        "Conversion settings",
        RULE,
        f"SAM ensemble             : {' '.join(sam_models)} ({len(sam_models)} model(s))",
        f"Inference image size     : {imgsz}",
        f"Scale factor(s)          : {' '.join(str(s) for s in scale_factors)}",
        f"Opening kernel           : {opening_kernel_percentage}",
        f"Fragment ratio           : {fragment_ratio}",
        f"Confidence source        : {confidence_source}",
        f"Confidence written       : {confidence_placement(save_confidence, confidence_dir)}",
        f"Polygons written         : {polygon_placement(save_polygon, polygon_dir, polygon_epsilon)}",
        f"Coordinates              : {coordinate_convention(normalize, precision)}",
        *(["OBB corners              : kept to 0.01 px"] if float_corners else []),
        f"Inference device         : {device if device else 'ultralytics default'}",
    ]
    if model_kwargs:
        lines.append(f"Extra model kwargs       : {model_kwargs}")

    if len(sam_models) % 2 == 0:
        lines += [
            "",
            "Note: majority voting needs floor(M/2)+1 of M models to agree, so this",
            "even-sized ensemble is stricter than the next larger odd one.",
        ]

    checkpoints, missing = checkpoint_section(sam_models, models_dir)
    lines += checkpoints
    lines += environment_section()

    lines += ["", "Inputs and outputs", RULE, f"images         : {img_source if img_source else 'not recorded'}"]
    n_images = count_images(img_source if img_source and img_source.is_dir() else None)
    if n_images is not None:
        lines.append(f"image count    : {n_images}")
    lines.append(f"HBB labels     : {hbb_dir if hbb_dir else 'not recorded'}")
    if hbb_dir:
        lines.append(f"HBB sha256     : {sha256_of_set(hbb_dir)}")
    lines.append(f"OBB labels     : {obb_dir if obb_dir else 'not recorded'}")
    if obb_dir:
        lines.append(f"OBB count      : {count(obb_dir, '*.txt')} .txt files")
    if total_boxes is not None:
        lines.append(f"OBB boxes      : {total_boxes}")
    if fallback_boxes is not None:
        share = fallback_boxes / total_boxes if total_boxes else 0.0
        lines.append(f"HBB fallbacks  : {fallback_boxes} ({share:.2%})")

    if notes:
        lines += ["", "Notes", RULE] + list(notes)
    lines += REPRODUCIBILITY
    return _write(out, lines, missing)


def attribution_section(model: str) -> List[str]:
    """
    How the weights are licensed and what they reference, as the Hugging Face Hub records it.

    Read from the Hub's model API when the record is written; nothing is known in advance or kept
    locally. A field the repository does not declare, or a Hub that cannot be reached, is written
    as such with the model page to check, and the provenance is still written.
    """
    from hbb2obb.detector import hf_repo
    from hbb2obb.hub import load_hub_record

    lines = ["", "Detector licence and attribution", RULE]
    repo = hf_repo(model)
    if repo is None:
        return lines + [
            "These weights are not a Hugging Face Hub file (a local file, another link, or an",
            "Ultralytics model name), so there is no Hub metadata to read their licence from.",
            "Credit their source by hand.",
        ]

    record = load_hub_record(repo)
    lines.append(f"Model page     : {record.page}")
    if record.error is not None:
        print(f"Warning: could not read the Hub metadata of {repo} ({record.error}); its licence is not recorded.")
        return lines + [
            f"Hub metadata   : could not be read ({record.error})",
            "               so the licence is not recorded here. Check the model page before",
            "               redistributing annotations drawn with these weights.",
        ]

    lines.append(f"Hub revision   : {record.revision or 'not reported'}")
    lines.append(f"Licence        : {record.licence or 'not declared on the Hub; check the model page'}")
    for doi in record.dois:
        lines.append(f"DOI            : https://doi.org/{doi}")
    for arxiv in record.arxiv:
        lines.append(f"arXiv          : https://arxiv.org/abs/{arxiv}")
    if not record.dois and not record.arxiv:
        lines.append("References     : no DOI or arXiv paper declared on the Hub; see the model page for how to cite")
    else:
        lines.append("Credit the weights as their licence requires; the model page says how to cite them.")
    return lines


def write_detection_provenance(
    out: Path,
    img_source: Optional[Path],
    hbb_dir: Optional[Path],
    model: str,
    weights: Optional[Path],
    imgsz: int,
    conf: float,
    iou: float,
    classes: Optional[Sequence[int]] = None,
    merged_with: Optional[Path] = None,
    model_kwargs: Optional[str] = None,
    device: Optional[str] = None,
    notes: Sequence[str] = (),
    normalize: bool = False,
    precision: Optional[int] = None,
    class_map: Optional[str] = None,
    max_det: Optional[int] = None,
    save_confidence: bool = True,
    merge_iou: Optional[float] = None,
) -> int:
    """
    Record the detector that drew a set of horizontal boxes.

    The command records every option that changes the files written, so running it again gives
    the same set; ``tests/test_detector.py`` re-runs it to hold that. Weights that are a Hugging Face
    Hub file also get the licence and references the Hub records for them, so the credit travels
    with the labels.
    """
    command = ["hbb2obb-detect", str(img_source) if img_source else "<img_source>"]
    if hbb_dir:
        command += ["--hbb_dir", str(hbb_dir)]
    # A predictor argument that came through --model_kwargs is replayed there, and not also as its
    # own flag, which hbb2obb-detect would refuse as a conflict.
    from hbb2obb.utils import process_ultralytics_kwargs

    passed_through = process_ultralytics_kwargs(model_kwargs)
    command += ["--model", model]
    for flag, value in (("imgsz", imgsz), ("conf", conf), ("iou", iou)):
        if flag not in passed_through:
            command += [f"--{flag}", str(value)]
    if classes and "classes" not in passed_through:
        command += ["--classes", *[str(c) for c in classes]]
    if class_map:
        command += ["--class_map", class_map]
    if max_det is not None and "max_det" not in passed_through:
        command += ["--max_det", str(max_det)]
    if device and "device" not in passed_through:
        command += ["--device", str(device)]
    if merged_with:
        command += ["--merge_with", str(merged_with)]
        if merge_iou is not None:
            command += ["--merge_iou", str(merge_iou)]
    if normalize:
        command += ["--normalize"]
    if precision is not None:
        command += ["--precision", str(precision)]
    if not save_confidence:
        command += ["--no_confidence"]
    if model_kwargs:
        command += ["--model_kwargs", model_kwargs]

    lines = header("HBB2OBB detection provenance")
    lines += [
        "",
        "Command that reproduces these annotations",
        RULE,
        shlex.join(command),
        "",
        "Detection settings",
        RULE,
        f"Model                    : {model}",
        f"Inference image size     : {imgsz}",
        f"Confidence threshold     : {conf}",
        f"NMS IoU threshold        : {iou}",
        f"Classes kept             : {' '.join(str(c) for c in classes) if classes else 'all'}",
        f"Class map                : {class_map if class_map else 'none, detector numbering'}",
        f"Max detections per image : {max_det if max_det is not None else 'ultralytics default'}",
        f"Confidence written       : {'6th column' if save_confidence else 'not written'}",
        f"Coordinates              : {coordinate_convention(normalize, precision)}",
        f"Inference device         : {device if device else 'ultralytics default'}",
    ]
    if model_kwargs:
        lines.append(f"Extra model kwargs       : {model_kwargs}")
    if merged_with:
        lines += [
            f"Merged with              : {merged_with}",
            f"Merge IoU                : {merge_iou if merge_iou is not None else 'not recorded'}",
            "  (the hand-drawn geometry was kept untouched; only confidences were attached)",
        ]

    missing = False
    lines += ["", "Detector checkpoint", RULE, model]
    if weights is not None and Path(weights).is_file():
        weights = Path(weights)
        lines.append(f"    path   : {weights}")
        lines.append(f"    size   : {weights.stat().st_size} bytes")
        lines.append(f"    sha256 : {sha256(weights)}")
    else:
        missing = True
        lines.append(f"    MISSING: {weights} does not exist, so no hash could be recorded")

    lines += attribution_section(model)

    lines += environment_section()
    lines += ["", "Inputs and outputs", RULE, f"images         : {img_source if img_source else 'not recorded'}"]
    n_images = count_images(img_source if img_source and img_source.is_dir() else None)
    if n_images is not None:
        lines.append(f"image count    : {n_images}")
    lines.append(f"HBB labels     : {hbb_dir if hbb_dir else 'not recorded'}")
    if hbb_dir:
        lines.append(f"HBB sha256     : {sha256_of_set(hbb_dir)}")

    if notes:
        lines += ["", "Notes", RULE] + list(notes)
    lines += REPRODUCIBILITY
    return _write(out, lines, missing)


def write_benchmark_provenance(
    out: Path,
    command: str,
    config_text: Optional[str],
    config_path: Optional[Path],
    runs: Sequence[dict],
    img_source: Optional[Path],
    hbb_dir: Optional[Path],
    gt_dir: Optional[Path],
    grid_description: str,
    elapsed_seconds: float,
    models_dir: Optional[Path] = None,
    notes: Sequence[str] = (),
) -> int:
    """
    Record a whole benchmark: what ran, over which labels, with which checkpoints.

    The label hashes are the part that makes the numbers meaningful later. An IoU is a
    statement about a specific set of boxes, and a set of boxes is easy to regenerate
    slightly differently without noticing.
    """
    lines = header("HBB2OBB benchmark provenance")
    lines += [
        "",
        "Command that reproduces this benchmark",
        RULE,
        command,
    ]
    if config_path is not None:
        lines += [
            "",
            "A copy of the configuration is written beside these results, so this folder",
            "re-runs on its own even when the repository is not at hand:",
            f"    hbb2obb-optimize -c {config_path}",
            "Paths inside it resolve against the working directory; adjust them if the folder",
            "has moved.",
        ]
    lines += [
        "",
        "Sweep",
        RULE,
        f"Runs                     : {len(runs)}",
        f"Grid per run             : {grid_description}",
        f"Total wall time          : {elapsed_seconds / 3600:.2f} h ({elapsed_seconds:.0f} s)",
        "",
    ]
    for run in runs:
        lines.append(f"  {run['name']:<44} {' '.join(run['sam_models'])}")

    lines += ["", "Inputs", RULE, f"images         : {img_source if img_source else 'not recorded'}"]
    n_images = count_images(img_source if img_source and img_source.is_dir() else None)
    if n_images is not None:
        lines.append(f"image count    : {n_images}")
    lines.append(f"HBB labels     : {hbb_dir if hbb_dir else 'not recorded'}")
    lines.append(f"HBB sha256     : {sha256_of_set(hbb_dir)}")
    lines.append(f"GT labels      : {gt_dir if gt_dir else 'not recorded'}")
    lines.append(f"GT sha256      : {sha256_of_set(gt_dir)}")

    used = []
    for run in runs:
        for name in run["sam_models"]:
            if name not in used:
                used.append(name)
    checkpoints, missing = checkpoint_section(used, models_dir, "SAM checkpoints used across all runs")
    lines += checkpoints
    lines += environment_section()

    if config_text is not None:
        lines += ["", "Benchmark configuration, verbatim", RULE] + config_text.rstrip("\n").splitlines()

    if notes:
        lines += ["", "Notes", RULE] + list(notes)
    lines += REPRODUCIBILITY
    return _write(out, lines, missing)
