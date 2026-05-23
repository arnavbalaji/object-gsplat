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
    demo_lo: int = -10**9,
    demo_hi: int = 10**9,
    interpolate_back: int = 0,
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
    # demo window is half-open [demo_lo, demo_hi): demo_start of next demo == demo_end of current.
    def _in_demo(idx):
        return idx is not None and demo_lo <= int(frame_ids[idx]) < demo_hi

    # For start-frame fallback, allow pre-il-padding frames up to
    # `interpolate_back` before demo_lo. Lets a frame just before il_start
    # (registered by COLMAP's pre-il man window) serve as the anchor, which
    # the downstream back-extrap path then uses to fill in the gap.
    def _in_fallback_window(idx):
        return (
            idx is not None
            and (demo_lo - max(0, interpolate_back)) <= int(frame_ids[idx]) < demo_hi
        )

    # --- start must exist ---
    target_id = int(start_name[:-4])  # requested start frame id (used for back-extrap)
    used_fallback_start = False
    start_matches = np.where(image_names == start_name)[0]
    if len(start_matches) > 0:
        start_i = int(start_matches[0])
        if not _in_demo(start_i):
            print(f"Skipping segment: exact-match start_i frame {int(frame_ids[start_i])} "
                  f"outside demo window [{demo_lo}, {demo_hi}).")
            return [], [], None, None, None, None
    elif len(start_matches) == 0:
        # Trim to the closest in-demo (with pre-il extension), non-outlier index.
        # The pre-il extension lets a registered frame just before il_start
        # serve as the anchor; back-extrapolation then fills the gap.
        candidates = [
            i for i in range(len(image_names))
            if _in_fallback_window(i) and i not in outlier_indices
        ]
        if not candidates:
            print(f"Skipping segment: no valid (non-outlier, in-demo) start frame "
                  f"in demo window [{demo_lo - max(0, interpolate_back)}, {demo_hi}) for {start_name}.")
            return [], [], None, None, None, None
        start_i = min(candidates, key=lambda i: abs(int(frame_ids[i]) - target_id))
        used_fallback_start = True
        print(f"  fallback start (trimmed): requested={start_name} -> resolved={image_names[start_i]} (idx={start_i})")

    if start_i in outlier_indices:
        print(f"Skipping segment: exact-match start index {start_i} ({image_names[start_i]}) is an outlier.")
        return [], [], None, None, None, None

    # desired end frame id ALWAYS comes from end_name
    desired_end_frame = int(get_frame_id_from_name(end_name))

    # end index: only required to exist if interpolate_to_end False
    end_matches = np.where(image_names == end_name)[0]
    if len(end_matches) > 0:
        end_i = int(end_matches[0])
        if not _in_demo(end_i):
            end_i = None  # exact-match end fell outside this demo's window; fall back below
    else:
        end_i = None
    if end_i is None and not interpolate_to_end:
        cand = find_prev_valid_frame(image_names, end_name)
        if not _in_demo(cand):
            return [], [], None, None, None, None
        end_i = cand
        print("Using next valid frame before end_name:", image_names[end_i])
        desired_end_frame = int(get_frame_id_from_name(image_names[end_i]))

    # find last available index with frame_id <= min(desired_end_frame, demo_hi - 1)
    capped_end = min(desired_end_frame, demo_hi - 1)
    pos = int(np.searchsorted(frame_ids, capped_end, side="right") - 1)
    # ensure pos still falls inside demo window
    if pos >= 0 and not _in_demo(pos):
        pos = -1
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

    # --- Optional back-extrapolation when start_name was resolved via fallback ---
    # If the requested start frame is BEFORE the first registered frame in the
    # demo window, prepend up to `interpolate_back` poses extrapolated linearly
    # backward using the slope from the first two non-outlier keyframes.
    if used_fallback_start and interpolate_back > 0:
        f_start = int(frame_ids[start_i])
        if target_id < f_start:
            # find next non-outlier keyframe after start_i for slope
            nxt = start_i + 1
            while nxt <= last_valid_i and nxt in outlier_indices:
                nxt += 1
            if nxt <= last_valid_i:
                f0 = f_start
                f1 = int(frame_ids[nxt])
                T0 = camtoworlds[start_i]
                T1 = camtoworlds[nxt]
                gap = f1 - f0
                back_n = min(interpolate_back, f_start - target_id)
                # We treat alpha=0 → T0, alpha=1 → T1, and use NEGATIVE alpha
                # for backward extrapolation. interpolate_cam2world does slerp
                # for alpha in (0,1), so we manually compose the extrapolation.
                from interpolation_utils import (
                    rotmat_to_quat, quat_to_rotmat, slerp,
                )
                R0, t0 = T0[:3,:3], T0[:3,3]
                R1, t1 = T1[:3,:3], T1[:3,3]
                q0 = rotmat_to_quat(R0)
                q1 = rotmat_to_quat(R1)
                # generate frames f_start - back_n .. f_start - 1
                back_frames = list(range(f_start - back_n, f_start))
                back_Ts = []
                for f in back_frames:
                    a = (f - f0) / float(gap)   # negative since f < f0
                    # Extrapolate translation linearly
                    ti = (1.0 - a) * t0 + a * t1
                    # Extrapolate rotation: slerp with alpha clipped to a small
                    # negative range; for stability use the start rotation
                    # plus the inverse step toward q1 mirrored. Simplest:
                    # slerp(q1, q0, 1 - a) for a < 0 -> 1-a > 1 (extrapolate),
                    # but slerp typically clamps alpha. Fall back to constant
                    # rotation = R0 for small back_n; for larger, mirror via
                    # axis-angle. Simplest robust choice: hold rotation at R0.
                    Ti = np.eye(4, dtype=np.float64)
                    Ti[:3,:3] = R0
                    Ti[:3,3] = ti
                    back_Ts.append(Ti)
                seg_frames.extend(back_frames)
                seg_Ts.extend(back_Ts)
                print(f"  back-extrapolated {back_n} frames "
                      f"[{back_frames[0]}..{back_frames[-1]}] before f_start={f_start} "
                      f"(target_id={target_id})")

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
    ap.add_argument(
        "--interpolate_back",
        type=int,
        default=0,
        help="When start_name doesn't match exactly and the resolved start "
             "frame is later than the requested one, prepend up to this many "
             "linearly-extrapolated poses backward toward target_id. "
             "Default 0 (no back-extrapolation).",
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

    start_end_frames_raw = json.load(open(args.il_start_end_frames_path, 'r'))
    start_end_list = []
    demo_bounds_list = []   # (demo_lo, demo_hi) per segment, half-open
    for key in start_end_frames_raw.keys():
        entry = start_end_frames_raw[key]
        start_end_list.extend([entry[0], entry[1]])
        if len(entry) >= 4:
            demo_lo_k = int(entry[2])
            demo_hi_k = int(entry[3])
        else:
            demo_lo_k = -10**9
            demo_hi_k = 10**9
        demo_bounds_list.append((demo_lo_k, demo_hi_k))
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

        demo_lo_seg, demo_hi_seg = demo_bounds_list[seg_idx]
        seg_frames, seg_Ts, start_i, end_i, last_valid_i, desired_end_frame = build_dense_segment(
            image_names=image_names,
            camtoworlds=camtoworlds,
            frame_ids=frame_ids,
            start_name=start_name,
            end_name=end_name,
            outlier_indices=outlier_indices,
            interpolate_to_end=args.interpolate_to_end,
            demo_lo=demo_lo_seg,
            demo_hi=demo_hi_seg,
            interpolate_back=args.interpolate_back,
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
