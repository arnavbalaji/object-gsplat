import os

from tqdm import tqdm
from simple_trainer import Runner, Config
from datasets.colmap import Parser, Parser_pose_only
import argparse
import numpy as np
import torch
import json 

def get_camera_center_from_camtoworld(camtoworld: np.ndarray) -> np.ndarray:
    """Extract camera center from cam-to-world matrix."""
    R = camtoworld[:3, :3]
    t = camtoworld[:3, 3]
    
    return camtoworld[:3, 3]

def find_prev_valid_frame(image_names: np.ndarray, target_name: str):
    """Find the previous valid frame index before the target_name."""
    target_frame_id = int(target_name.rsplit(".", 1)[0])
    candidate_indices = []
    for i, name in enumerate(image_names):
        frame_id = int(name.rsplit(".", 1)[0])
        if frame_id < target_frame_id:
            candidate_indices.append(i)
    if not candidate_indices:
        return None
    return [max(candidate_indices)]

def find_next_valid_frame(image_names: np.ndarray, target_name: str):
    """Find the next valid frame index after the target_name."""
    target_frame_id = int(target_name.rsplit(".", 1)[0])
    candidate_indices = []
    for i, name in enumerate(image_names):
        frame_id = int(name.rsplit(".", 1)[0])
        if frame_id > target_frame_id:
            candidate_indices.append(i)
    if not candidate_indices:   
        return None
    return [min(candidate_indices)]
def get_frame_id_from_name(name: str) -> int:
    """
    Get integer frame id from a filename of the form '000036.png'.

    Assumes:
      - name is '<6-digit integer>.png'
      - zero-padded with zfill(6), e.g. '000036.png'
    """
    # Remove extension, e.g. '000036'
    stem = name.rsplit(".", 1)[0]
    if not (stem.isdigit() and len(stem) == 6):
        raise ValueError(f"Unexpected image name format (expected 6-digit integer): {name}")
    return int(stem)
def parse_args():
    parser = argparse.ArgumentParser(description="Run the GSPLAT renderer")
    parser.add_argument("--ckpt", type=str, required=True, help="Path to the checkpoint file")
    parser.add_argument("--data_dir", type=str, required=False, help="Path to the data directory")
    #parser.add_argument("--scene_data_dir", type=str, required=True, help="Path to the scene data directory")
    parser.add_argument("--scene_poses", type=str, required=True, help="Path to the scene poses npz file")
    parser.add_argument("--object_poses", type=str, required=True, help="Path to the object poses npz file")
    parser.add_argument("--out_dir", type=str, default="render_object_output", help="Output directory for rendered images")
    parser.add_argument("--start_frame", type=str, default="", help="Start index of the frame to render")
    parser.add_argument("--end_frame", type=str, default="", help="End index of the frame to render")
    #parser.add_argument("--nvs_poses_json", type=str, required=True, help="Path to the poses json file")
    parser.add_argument("--scale", type=float, default=1.0, help="Scaling factor for the deltas")
    parser.add_argument("--start_stop_json", type=str, default="", help="Path to the start/stop json file")
    parser.add_argument("--demo_names", type=str, nargs='+', default=[], help="Space separated demo names")
    parser.add_argument("--nvs_poses_root", type=str, default="", help="Root directory for NVS poses")
    parser.add_argument("--debug", action='store_true', help="Enable debug mode")
    return parser.parse_args()

if __name__ == "__main__":

    args = parse_args()
    start_stop = json.load(open(args.start_stop_json, 'r'))
    nvs_pose_root = args.nvs_poses_root
   # args.debug = True
    
    # pose_json = json.load(open(args.nvs_poses_json, 'r'))


    # cam_deltas = pose_json['cam_deltas']
    # base_deltas = pose_json['base_deltas']
   
    
   
    
    object_poses = np.load(args.object_poses, allow_pickle=True)
    scene_poses = np.load(args.scene_poses, allow_pickle=True)

    # image_names_object = np.array(parser_object.image_names, dtype=object)   # (N,)
    # image_names_scene = np.array(parser.image_names, dtype=object)   # (N,)
    # print("Image names:", image_names_object)
    # print("Image names scene:", image_names_scene[:10])
    # camtoworlds_object = np.array(parser_object.camtoworlds, dtype=np.float64)  # (N, 4, 4)
    # camtoworlds_scene = np.array(parser.camtoworlds, dtype=np.float64)  # (N, 4, 4)

    cfg = Config()
    cfg.result_dir = args.out_dir
    cfg.ckpt = [args.ckpt]
    cfg.data_dir = args.data_dir  # not used

    runner = Runner(0, 0, 1, cfg)
    cam_poses = {}
    out_Ts = []
    out_Ts_scene = []
    image_names = []
    parser_object = runner.parser
    if cfg.ckpt is not None:
            # run eval only
            ckpts = [
                torch.load(file, map_location=runner.device, weights_only=True)
                for file in cfg.ckpt
            ]
    for k in runner.splats.keys():
        runner.splats[k].data = torch.cat([ckpt["splats"][k] for ckpt in ckpts])
    #import pdb; pdb.set_trace()
    if args.demo_names is None or len(args.demo_names) == 0:
        args.demo_names = list(start_stop.keys())
    for demo_name in tqdm(args.demo_names):
        out_Ts = []
        out_Ts_scene = []
        image_names = []
        start, stop, _, _ =  start_stop[demo_name]
        start_frame = str(start).zfill(6) + ".png"
        end_frame = str(stop).zfill(6) + ".png"
        if not args.debug:
            nvs_cam_deltas = np.load(f"{nvs_pose_root}/{demo_name}/cam_deltas.npy", allow_pickle=True)
            nvs_base_deltas = np.load(f"{nvs_pose_root}/{demo_name}/base_deltas.npy", allow_pickle=True)
        can_process = True
        if args.debug:
            print("In debug mode, using zero deltas")
            nvs_cam_deltas = np.array([[0, 0, 0, 0]])
            nvs_base_deltas = np.array([[0, 0, 0, 0]])
        start_match = np.where(object_poses['image_names'] == start_frame)[0]
        if len(start_match) == 0:
            start_match = find_next_valid_frame(object_poses['image_names'], start_frame)
        end_match = np.where(object_poses['image_names'] == end_frame)[0]
        if len(end_match) == 0:
                end_match = find_prev_valid_frame(object_poses['image_names'], end_frame)
       
        if start_match is None or end_match is None:
            can_process = False
        
        start_idx = int(start_match[0])
        end_idx = int(end_match[0])
        if start_idx >= end_idx:
            can_process = False
        if can_process:
            for idx  in range(start_idx, end_idx + 1):
                image_name = object_poses['image_names'][idx]
        
                scene_idx = np.where(scene_poses['image_names'] == image_name)[0][0]
            #first_frame = get_frame_id_from_name(image_names[start_i])
                out_Ts.append(object_poses['camtoworld'][idx])
                out_Ts_scene.append(scene_poses['camtoworld'][scene_idx])
                image_names.append(image_name)
                

            cam_poses["camtoworld_object"] = np.array(out_Ts)
            cam_poses["camtoworld_scene"] = np.array(out_Ts_scene)
            cam_poses["image_names"] = image_names    
            #import pdb; pdb.set_trace()
            runner.render_dir = f"{args.out_dir}/{demo_name}"
            os.makedirs(runner.render_dir, exist_ok=True)
            runner.eval_obj_synthesis(cam_poses, nvs_cam_deltas, nvs_base_deltas, args.scale)

        else:
            print(f"Skipping demo {demo_name} due to no valid frames in range")

