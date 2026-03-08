import os

from tqdm import tqdm
from simple_trainer import Runner, Config
from datasets.colmap import Parser, Parser_pose_only
import argparse
import numpy as np
import torch
import json 
import random
from interpolation_utils import interpolate_cam2world
def inv_se3(T):
    Rm = T[:3, :3]
    t  = T[:3, 3]
    Ti = np.eye(4, dtype=np.float32)
    Ti[:3, :3] = Rm.T
    Ti[:3, 3]  = -Rm.T @ t
    return Ti

#(ref_pose, ref_cam_pose, cam_poses['camtoworld_object'][0], cam_poses["camtoworld_scene"][0]

def get_object_poses(obj_poses, cam_poses):
    out_poses = []
    for i in range(len(obj_poses)):
        obj_pose = obj_poses[i]
        cam_pose = cam_poses[i]
        obj_world = cam_pose @ inv_se3(obj_pose)
        out_poses.append(obj_world)
    return out_poses


def interpolate_pose(obj1_pose, cam1_pose, obj2_poses, cam2_poses, selection_idx):
    obj_world_1 = cam1_pose @ inv_se3(obj1_pose)
    obj_poses = []    
    for i in range(len(obj2_poses)):
        obj_world_2 = cam2_poses[i] @ inv_se3(obj2_poses[i])
        obj_poses.append(interpolate_cam2world(obj_world_2, obj_world_1, 20)[selection_idx])
    return obj_poses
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

    #import pdb; pdb.set_trace()
    object_poses = np.load(args.object_poses, allow_pickle=True)
    scene_poses = np.load(args.scene_poses, allow_pickle=True)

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

    # ref_poses_dict = {
    #     "demo_0": "000447.png",
       
    #    # "demo_2": "001251.png",
    #     "demo_3": "002166.png",
    # }
    if args.demo_names is None or len(args.demo_names) == 0:
        args.demo_names = list(start_stop.keys())

    my_rng = random.Random() 
    for demo_name in tqdm(args.demo_names):

        out_Ts = []
        out_Ts_scene = []
        image_names = []
        ref_cams = []
        start, stop, _, _ =  start_stop[demo_name]
        start_frame = str(start).zfill(6) + ".png"
        end_frame = str(stop).zfill(6) + ".png"
        if not args.debug:
            nvs_cam_deltas = np.load(f"{nvs_pose_root}/{demo_name}/cam_deltas.npy", allow_pickle=True)
            nvs_base_deltas = np.load(f"{nvs_pose_root}/{demo_name}/base_deltas.npy", allow_pickle=True)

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
            continue
        
      #  import pdb; pdb.set_trace()

        for idx  in range(start_match[0], end_match[0] + 1):
            image_name = object_poses['image_names'][idx]
            scene_pose = scene_poses['camtoworld'][np.where(scene_poses['image_names'] == image_name)[0][0]]
            object_pose = object_poses['camtoworld'][idx]
            out_Ts.append(object_pose)
            out_Ts_scene.append(scene_pose)
            image_names.append(image_name)



        cam_poses["camtoworld_object"] = np.array(out_Ts)
        cam_poses["camtoworld_scene"] = np.array(out_Ts_scene)
        cam_poses["image_names"] = image_names    
        #import pdb; pdb.set_trace()
        runner.render_dir = f"{args.out_dir}/{demo_name}"
        os.makedirs(runner.render_dir, exist_ok=True)
        candidate_indices = [
            i for i in range(len(object_poses['image_names']))
            if i < start_match[0] or i > end_match[0]
        ]
        ref_pose_idx = my_rng.choice(candidate_indices)
        print("Selected reference pose name: ", object_poses['image_names'][ref_pose_idx])
        ref_pose = object_poses['camtoworld'][ref_pose_idx]
        ref_image_name = object_poses['image_names'][ref_pose_idx]
        ref_cam_idx = np.where(scene_poses['image_names'] == ref_image_name)[0][0]
        ref_cam_pose = scene_poses['camtoworld'][ref_cam_idx]
    #     # ref_pose_name = [ref_poses_dict[demo] for demo in args.demo_names if demo != demo_name]

    #     # ref_poses = [object_poses['camtoworld'][np.where(object_poses['image_names'] == ref_name)[0][0]] for ref_name in ref_pose_name]
    #     # ref_cam_poses = [scene_poses['camtoworld'][np.where(scene_poses['image_names'] == ref_name)[0][0]] for ref_name in ref_pose_name]
    #     my_rng = random.Random() 
    #     idx = my_rng.choice(range(len(ref_poses)))
    #     ref_pose = ref_poses[idx]
    #     ref_cam_pose = ref_cam_poses[idx]
    #    # import pdb; pdb.set_trace()
    #     selection_idx = my_rng.choice(range(20))
    #    # print(f"Selected interpolation index: {selection_idx}")
        
        
        selection_idx = my_rng.choice(range(6, 18))
        print("Selected interpolation index: ", selection_idx)
        #import pdb; pdb.set_trace()
        object_poses = interpolate_pose(ref_pose, ref_cam_pose, cam_poses['camtoworld_object'], cam_poses["camtoworld_scene"], selection_idx)
        #object_poses = get_object_poses(out_Ts, ref_cams)

 
        #runner.eval_obj_synthesis(cam_poses, nvs_cam_deltas, nvs_base_deltas, args.scale)
        runner.eval_distractor_interpolate(cam_poses=cam_poses, cam_deltas=nvs_cam_deltas, base_deltas=nvs_base_deltas, obj_poses=object_poses, scale=args.scale)


    #runner.eval_obj_synthessis(cam_poses, nvs_cam_deltas, nvs_base_deltas, args.scale)
    #runner.eval_distractor_interpolate("002166.png", ["000647.png", "000447.png"], cam_poses)



