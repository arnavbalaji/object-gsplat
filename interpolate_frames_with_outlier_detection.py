#!/usr/bin/env python3
"""
Interpolate cam2world poses using the COLMAP Parser, with automatic outlier detection.

- Detects outlier camera poses using kNN density estimation before interpolation.
- Uses examples.datasets.colmap.Parser to load camtoworlds (optionally normalized).
- start/end names come from a numpy array (start_end_frames) of alternating
  start_name, end_name entries.

Behavior:
- Default: end_name must exist in parser.image_names; interpolate from start_i..end_i (inclusive).
- If --interpolate_to_end is set: end_name may NOT exist in parser.image_names.
  We interpret end_name's numeric frame-id as the desired end frame, interpolate
  as far as COLMAP poses exist (skipping outliers), then HOLD the last available
  pose constant until the desired end frame.

Output:
- Saves dense camtoworld poses and frame indices.
"""

import argparse
import json
import numpy as np

from examples.datasets.colmap import Parser
from interpolation_utils import (
    get_frame_id_from_name,
    interpolate_cam2world,
)
from detect_outliers import detect_pose_outliers


def find_prev_valid_frame(image_names: np.ndarray, target_name: str) -> np.ndarray:
    """
    Find the previous valid frame before target_name in image_names.

    Returns:
      np.ndarray of indices where image_names[index] is the previous valid frame.
    """
    target_frame_id = get_frame_id_from_name(target_name)
    frame_ids = np.array([get_frame_id_from_name(n) for n in image_names], dtype=np.int32)
    pos = int(np.searchsorted(frame_ids, target_frame_id, side="left") - 1)
    if pos < 0:
        return None
    return np.where(image_names == image_names[pos])[-1][0]

def find_next_valid_frame(image_names: np.ndarray, target_name: str) -> np.ndarray:
    """
    Find the next valid frame after target_name in image_names.

    Returns:
      np.ndarray of indices where image_names[index] is the next valid frame.
    """
    target_frame_id = get_frame_id_from_name(target_name)
    frame_ids = np.array([get_frame_id_from_name(n) for n in image_names], dtype=np.int32)
    pos = int(np.searchsorted(frame_ids, target_frame_id, side="right"))
    if pos >= len(image_names):
        return None
    return np.where(image_names == image_names[pos])[0][0]


def build_dense_segment(
    image_names: np.ndarray,         # (N,) object
    camtoworlds: np.ndarray,         # (N,4,4)
    frame_ids: np.ndarray,           # (N,) int32
    start_name: str,
    end_name: str,
    outlier_indices: set,
    interpolate_to_end: bool,
):
    """
    Returns:
      seg_frames: List[int]
      seg_Ts:     List[np.ndarray] each (4,4)
      start_i: int
      end_i: int|None  (None if end_name missing and interpolate_to_end True)
      last_valid_i: int (last keyframe index used for interpolation/hold)
      desired_end_frame: int
    """
    # --- start must exist ---
    start_matches = np.where(image_names == start_name)[0]
    if len(start_matches) > 0:
        start_i = int(start_matches[0])
    elif len(start_matches) == 0:
        target_id = int(start_name[:-4])
        next_i = find_next_valid_frame(image_names, start_name)
        prev_i = find_prev_valid_frame(image_names, start_name)
        next_dist = abs(int(image_names[next_i][:-4]) - target_id) if next_i is not None else float('inf')
        prev_dist = abs(int(image_names[prev_i][:-4]) - target_id) if prev_i is not None else float('inf')
        if prev_dist <= next_dist:
            start_i = prev_i
        else:
            start_i = next_i
        if start_i is None or min(next_dist, prev_dist) > 100:
            print("Skipping segment with no valid start frame within 100 frames.")
            return [], [], None, None, None, None

    if start_i in outlier_indices:
        print(f"Skipping segment: start index {start_i} ({start_name}) is an outlier.")
        return [], [], None, None, None, None

    # desired end frame id ALWAYS comes from end_name
    desired_end_frame = int(get_frame_id_from_name(end_name))

    # end index: only required to exist if interpolate_to_end False
    end_matches = np.where(image_names == end_name)[0]
    if len(end_matches) > 0:
        end_i = int(end_matches[0])
    else:
        end_i = None
        if not interpolate_to_end:
            end_i = find_prev_valid_frame(image_names, end_name)
            if end_i is None:
                return [], [], None, None, None, None
            print("Using next valid frame before end_name:", image_names[end_i])
            desired_end_frame = int(get_frame_id_from_name(image_names[end_i]))

    # find last available index with frame_id <= desired_end_frame
    pos = int(np.searchsorted(frame_ids, desired_end_frame, side="right") - 1)
    if pos < start_i:
        print(
            f"Skipping segment: desired_end_frame={desired_end_frame} is before "
            f"start frame {frame_ids[start_i]} (start_name={start_name})"
        )
        return [], [], None, None, None, None

    last_valid_i = pos
    while last_valid_i in outlier_indices:
        last_valid_i -= 1
        if last_valid_i < start_i:
            raise ValueError("No non-outlier keyframes available up to desired_end_frame.")

    # If end_i exists and is earlier than last_valid_i (shouldn't happen if frame_ids sorted),
    # clamp last_valid_i to end_i when not interpolate_to_end.
    if (end_i is not None) and (not interpolate_to_end):
        if last_valid_i > end_i:
            last_valid_i = end_i

    seg_frames = []
    seg_Ts = []

    # --- Interpolate between available keyframes from start_i -> last_valid_i ---
    idx = start_i
    while idx < last_valid_i:
        tmp_idx = idx + 1
        while tmp_idx in outlier_indices:
            tmp_idx += 1

        if tmp_idx > last_valid_i:
            break

        T0 = camtoworlds[idx]
        T1 = camtoworlds[tmp_idx]
        name0 = image_names[idx]
        name1 = image_names[tmp_idx]

        f0 = int(get_frame_id_from_name(name0))
        f1 = int(get_frame_id_from_name(name1))

        gap = f1 - f0
        if gap <= 0:
            raise ValueError(
                f"Non-positive frame gap ({gap}) between frames {f0} and {f1} "
                f"for indices {idx}, {tmp_idx}"
            )

        # Always add the starting frame of this segment edge
        seg_frames.append(f0)
        seg_Ts.append(T0)

        # Fill intermediate frames f0+1 .. f1-1
        num_intermediate = gap - 1
        if num_intermediate > 0:
            inter_Ts = interpolate_cam2world(T0, T1, num_intermediate)
            for k in range(1, gap):
                seg_frames.append(f0 + k)
                seg_Ts.append(inter_Ts[k - 1])

        idx = tmp_idx

    # Add the last valid keyframe pose if we didn't already (or if segment is empty)
    f_last = int(frame_ids[last_valid_i])
    T_last = camtoworlds[last_valid_i]
    if len(seg_frames) == 0 or seg_frames[-1] != f_last:
        seg_frames.append(f_last)
        seg_Ts.append(T_last)

    # --- If interpolate_to_end: hold the last pose constant up to desired_end_frame ---
    if interpolate_to_end and desired_end_frame > f_last:
        for f in range(f_last + 1, desired_end_frame + 1):
            seg_frames.append(f)
            seg_Ts.append(T_last)

    # If not interpolate_to_end: enforce that desired_end_frame equals the end keyframe frame id
    if not interpolate_to_end:
        f_end = int(frame_ids[end_i])

    return seg_frames, seg_Ts, start_i, end_i, last_valid_i, desired_end_frame


def main():
    ap = argparse.ArgumentParser(
        description=(
            "Interpolate cam2world poses between COLMAP keyframes using Parser,\n"
            "with automatic outlier pose detection.\n"
            "If --interpolate_to_end is set, end_name may be missing; we hold the last pose."
        )
    )
    ap.add_argument("--data_dir", type=str, required=True)
    ap.add_argument("--factor", type=int, default=1)
    ap.add_argument("--normalize", action="store_true")
    ap.add_argument("--test_every", type=int, default=8)
    ap.add_argument(
        "--il_start_end_frames_path",
        type=str,
        required=True,
        help="npy file containing [start0, end0, start1, end1, ...] names",
    )
    ap.add_argument("--out_npz", type=str, default="interp_cam2world_from_parser.npz")
    ap.add_argument("--k", type=int, default=10,
                    help="kNN neighbors for outlier detection (default 10)")
    ap.add_argument("--perc", type=float, default=90.0,
                    help="Percentile threshold for outlier detection (default 90.0)")
    ap.add_argument(
        "--interpolate_to_end",
        action="store_true",
        help="If set, end_name may not exist; interpolate until last available pose then hold.",
    )
    args = ap.parse_args()

    parser = Parser(
        data_dir=args.data_dir,
        factor=args.factor,
        normalize=args.normalize,
        test_every=args.test_every,
    )

    camtoworlds = np.array(parser.camtoworlds, dtype=np.float64)
    outlier_mask, _, thr = detect_pose_outliers(camtoworlds, k=args.k, perc=args.perc)
    outlier_indices = set(int(i) for i in np.where(outlier_mask)[0])
    print(f"[outlier detection] {len(outlier_indices)}/{len(camtoworlds)} poses flagged "
          f"(threshold={thr:.4f})")

    start_end_frames = json.load(open(args.il_start_end_frames_path, 'r'))
    start_end_list = []
    for key in start_end_frames.keys():
        start_end_list.extend([start_end_frames[key][0], start_end_frames[key][1]])
    start_end_frames = start_end_list

    image_names = np.array(parser.image_names, dtype=object)
    frame_ids = np.array([get_frame_id_from_name(n) for n in image_names], dtype=np.int32)

    # Global outputs across all segments
    out_frames = []
    out_Ts = []

    # Track per-segment info (optional, helpful for debugging)
    seg_meta = []

    num_pairs = len(start_end_frames) // 2
    for seg_idx in range(num_pairs):
        start_name = start_end_frames[2 * seg_idx]
        if "frame" in image_names[0]:
            start_name = "frame_" + str(start_name).zfill(10) + ".jpg"
            end_name = "frame_" + str(start_end_frames[2 * seg_idx + 1]).zfill(10) + ".jpg"
        else:
            start_name = str(start_name).zfill(6) + ".png"
            end_name = str(start_end_frames[2 * seg_idx + 1]).zfill(6) + ".png"

        seg_frames, seg_Ts, start_i, end_i, last_valid_i, desired_end_frame = build_dense_segment(
            image_names=image_names,
            camtoworlds=camtoworlds,
            frame_ids=frame_ids,
            start_name=start_name,
            end_name=end_name,
            outlier_indices=outlier_indices,
            interpolate_to_end=args.interpolate_to_end,
        )
        if len(seg_frames) == 0:
            print(f"[INFO] Skipping segment {seg_idx} with start_name={start_name}, end_name={end_name}")
            continue
        print(f"[INFO] Segment {seg_idx}: start_name={start_name}, end_name={end_name}")
        print(f"[INFO]   start_i={start_i}, end_i={end_i}, last_valid_i={last_valid_i}")
        print(f"[INFO]   dense frames: [{seg_frames[0]} .. {seg_frames[-1]}] (count={len(seg_frames)})")

        out_frames.extend(seg_frames)
        out_Ts.extend(seg_Ts)

        seg_meta.append(
            dict(
                segment_index=seg_idx,
                start_name=str(start_name),
                end_name=str(end_name),
                start_i=int(start_i),
                end_i=None if end_i is None else int(end_i),
                last_valid_i=int(last_valid_i),
                desired_end_frame=int(desired_end_frame),
                first_frame=int(seg_frames[0]),
                last_frame_inclusive=int(seg_frames[-1]),
                count=int(len(seg_frames)),
            )
        )

    out_frames_arr = np.array(out_frames, dtype=np.int32)
    out_Ts_arr = np.stack(out_Ts, axis=0)
    out_names = np.array([f"{int(f):06d}.png" for f in out_frames_arr], dtype=object)

    np.savez(
        args.out_npz,
        camtoworld=out_Ts_arr,
        frame_indices=out_frames_arr,
        image_names=out_names,
        normalize=bool(args.normalize),
        factor=int(args.factor),
        interpolate_to_end=bool(args.interpolate_to_end),
        outlier_indices=np.array(sorted(list(outlier_indices)), dtype=np.int32),
        segment_meta=np.array(seg_meta, dtype=object),
    )

    print(f"[DONE] Saved {out_Ts_arr.shape[0]} camtoworld poses to {args.out_npz}")


if __name__ == "__main__":
    main()
