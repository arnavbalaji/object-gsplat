"""
Render a trained object gsplat model for all interpolated poses, saving one MP4 per demo.

Usage:
    python render_object.py \
        --ckpt /path/to/ckpt_59999_rank0.pt \
        --data_dir /path/to/filtered_obj_0_all_0.9 \
        --poses /path/to/obj_poses_interpolated.npz \
        --global_json /path/to/global_start_end_frames.json \
        --result_dir /path/to/object_gsplat_results \
        [--fps 5] [--sample_every 10]
"""

import argparse
import json
import os

import imageio
import numpy as np
import torch

from simple_trainer import Runner, Config


def parse_args():
    parser = argparse.ArgumentParser(description="Render object gsplat per demo → MP4")
    parser.add_argument("--ckpt", type=str, required=True, help="Path to checkpoint .pt file")
    parser.add_argument("--data_dir", type=str, required=True, help="Object model root dir (for COLMAP Parser)")
    parser.add_argument("--poses", type=str, required=True, help="Path to obj_poses_interpolated.npz")
    parser.add_argument("--global_json", type=str, required=True, help="Path to global_start_end_frames.json")
    parser.add_argument("--result_dir", type=str, required=True, help="Output directory for MP4 files")
    parser.add_argument("--fps", type=int, default=5, help="Video frame rate (default: 5)")
    parser.add_argument("--sample_every", type=int, default=None, help="If set, use every Nth pose instead of all (e.g. 10)")
    return parser.parse_args()


def main():
    args = parse_args()

    # --- Setup Runner ---
    cfg = Config()
    cfg.ckpt = [args.ckpt]
    cfg.data_dir = args.data_dir
    cfg.result_dir = args.result_dir

    runner = Runner(0, 0, 1, cfg)

    # Load checkpoint splats
    ckpts = [
        torch.load(f, map_location=runner.device, weights_only=True)
        for f in cfg.ckpt
    ]
    for k in runner.splats.keys():
        runner.splats[k].data = torch.cat([ckpt["splats"][k] for ckpt in ckpts])

    # --- Load poses NPZ ---
    poses_data = np.load(args.poses, allow_pickle=True)
    camtoworlds = poses_data["camtoworld"]       # (M, 4, 4)
    frame_indices = poses_data["frame_indices"]  # (M,)
    segment_meta = poses_data["segment_meta"]    # array of dicts

    # --- Load demo names from global JSON (key order = segment order) ---
    with open(args.global_json, "r") as f:
        global_json = json.load(f)
    demo_names = list(global_json.keys())

    # --- Get intrinsics K from valset ---
    valloader = torch.utils.data.DataLoader(
        runner.valset, batch_size=1, shuffle=False, num_workers=1
    )
    for data in valloader:
        K = data["K"].to(runner.device)
        height, width = data["image"].shape[1:3]
        break

    # --- Output dir ---
    render_dir = os.path.join(args.result_dir, "test_object_results")
    os.makedirs(render_dir, exist_ok=True)

    # --- Render per demo ---
    for seg in segment_meta:
        seg_idx = int(seg["segment_index"])
        first_frame = int(seg["first_frame"])
        last_frame = int(seg["last_frame_inclusive"])
        demo_name = demo_names[seg_idx] if seg_idx < len(demo_names) else f"segment_{seg_idx}"

        # Select poses for this segment
        mask = (frame_indices >= first_frame) & (frame_indices <= last_frame)
        seg_poses = camtoworlds[mask]  # (N_seg, 4, 4)
        seg_frames = frame_indices[mask]

        # Optionally subsample
        if args.sample_every is not None and args.sample_every > 1:
            seg_poses = seg_poses[::args.sample_every]
            seg_frames = seg_frames[::args.sample_every]

        if len(seg_poses) == 0:
            print(f"[WARNING] No poses found for {demo_name} (frames {first_frame}-{last_frame}), skipping.")
            continue

        print(f"[INFO] Rendering {demo_name}: {len(seg_poses)} frames ({first_frame} → {last_frame})")

        mp4_path = os.path.join(render_dir, f"{demo_name}.mp4")
        frames_dir = os.path.join(render_dir, demo_name, "frames")
        alphas_dir = os.path.join(render_dir, demo_name, "alphas")
        os.makedirs(frames_dir, exist_ok=True)
        os.makedirs(alphas_dir, exist_ok=True)

        writer = imageio.get_writer(mp4_path, fps=args.fps, codec="libx264", quality=8)

        camtoworlds_t = torch.tensor(seg_poses, dtype=torch.float32).to(runner.device)

        with torch.no_grad():
            for i in range(len(seg_poses)):
                frame_idx = f"{int(seg_frames[i]):06d}"
                c2w = camtoworlds_t[i:i+1]  # (1, 4, 4)
                colors, alphas, _ = runner.rasterize_splats(
                    camtoworlds=c2w,
                    Ks=K,
                    width=width,
                    height=height,
                    sh_degree=cfg.sh_degree,
                    near_plane=cfg.near_plane,
                    far_plane=cfg.far_plane,
                    masks=None,
                    render_mode="RGB+ED",
                )  # [1, H, W, 3]
                colors = torch.clamp(colors, 0.0, 1.0)
                frame_np = (colors.squeeze(0).cpu().numpy() * 255).astype(np.uint8)

                # MP4
                writer.append_data(frame_np)
                # PNG frame
                imageio.imwrite(os.path.join(frames_dir, f"rendered_{frame_idx}.png"), frame_np)
                # Alpha NPZ
                np.savez_compressed(
                    os.path.join(alphas_dir, f"gen_alpha_{frame_idx}.npz"),
                    alphas=alphas.squeeze(0).cpu().numpy(),
                )

        writer.close()
        print(f"[INFO] Saved {mp4_path} + frames/alphas under {os.path.join(render_dir, demo_name)}")

    print("[DONE] All demos rendered.")


if __name__ == "__main__":
    main()
