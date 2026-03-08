import numpy as np
import glob
import os
from PIL import Image
def gen_images_with_alpha(images,  alphas, bg_pixel=1):

    
    canvas = np.ones_like(images) * bg_pixel
    for i in range(len(images)):
        canvas[i] = images[i] * alphas[i] + canvas[i] * (1 - alphas[i])
    return canvas


path = "/data/sateesh/3D-moma/27th_feb_exp1_processed/object_gsplat_results_new_wg_iou_0.7_obj_0/renders"

images = glob.glob(os.path.join(path, "*_reconstructed.png"))

alphas = glob.glob(os.path.join(path, "*_alphas.npz"))

out_dir = os.path.join(path, "images_with_bg")
os.makedirs(out_dir, exist_ok=True)

images = sorted(images)
alphas = sorted(alphas)
for img_path, alpha_path in zip(images, alphas):
    img = np.array(Image.open(img_path)).astype(np.float32) / 255.0
    alpha = np.load(alpha_path)['alphas'].astype(np.float32)
   # import pdb; pdb.set_trace()

    img_with_alpha = gen_images_with_alpha(img, alpha)

    out_path = os.path.join(out_dir, os.path.basename(img_path).replace("_reconstructed.png", "_with_alpha.png"))
    Image.fromarray((img_with_alpha * 255).astype(np.uint8)).save(out_path)
