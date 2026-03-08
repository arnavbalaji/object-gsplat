from simple_trainer import Runner, Config
import argparse
import numpy as np
import torch
def parse_args():
    parser = argparse.ArgumentParser(description="Run the GSPLAT renderer")
    parser.add_argument("--ckpt", type=str, required=True, help="Path to the checkpoint file")
    parser.add_argument("--data_dir", type=str, default="", help="Path to the data directory")
    return parser.parse_args()
if __name__ == "__main__":

    args = parse_args()
    cfg = Config()
    cfg.result_dir = "feb_18_milk_bottle_nvs"
    cfg.ckpt = [args.ckpt]
    cfg.data_dir = args.data_dir
    runner = Runner(0, 0, 1, cfg)
    if cfg.ckpt is not None:
        # run eval only
        ckpts = [
            torch.load(file, map_location=runner.device, weights_only=True)
            for file in cfg.ckpt
        ]
        for k in runner.splats.keys():
            runner.splats[k].data = torch.cat([ckpt["splats"][k] for ckpt in ckpts])
        step = ckpts[0]["step"]

        #poses = np.load("/data/sateesh/3D-moma/jan_10_processed/filtered_obj_0_all_0.9/obj_poses_interpolated.npz", allow_pickle=True)
        #runner.eval_test(poses)
        runner.eval_circle(stage="train", step=1)



