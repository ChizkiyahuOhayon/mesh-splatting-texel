# mesh-splatting-texel

Decoupled per-face texel appearance carrier for opaque mesh splatting. A research fork of MeshSplatting.

**MeshSplatting: Differentiable Rendering with Opaque Meshes** [CVPR 2026]<br>
Jan Held, Sanghyun Son, Renaud Vandeghen, Daniel Rebain, Matheus Gadelha, Yi Zhou, Anthony Cioppa, Ming C. Lin, Marc Van Droogenbroeck, Andrea Tagliasacchi

[Project page](https://meshsplatting.github.io) · [arXiv](https://arxiv.org/abs/2512.06818) · [Official code](https://github.com/meshsplatting/mesh-splatting)

![MeshSplatting teaser](assets/teaser.png)

The upstream authors list a real-time viewer as coming soon.

## Install

The code has been used and tested with Python 3.11 and CUDA 12.6.

Clone the repository with its submodules:

```bash
git clone https://github.com/meshsplatting/mesh-splatting --recursive
cd mesh-splatting
```

Then install the dependencies in a virtual environment:

```bash
micromamba create -n mesh_splatting python=3.11
micromamba activate mesh_splatting
micromamba install nvidia/label/cuda-12.6.0::cuda

pip install torch==2.7.1 torchvision==0.22.1
pip install -r requirements.txt
```

Finally, compile the custom CUDA kernels:

```bash
bash compile.sh
cd submodules/simple-knn
pip install . --no-build-isolation
cd submodules/effrdel
pip install -e .
```

Optional. The codebase includes the drop-in replacements from [Taming-3dgs](https://humansensinglab.github.io/taming-3dgs/)<sup>1</sup> with [fused ssim](https://github.com/rahul-goel/fused-ssim/tree/main) to shorten training. Install fused_ssim:

```
# Install from GitHub (recommended)
pip install git+https://github.com/rahul-goel/fused-ssim/ --no-build-isolation

# Or clone and install locally
git clone https://github.com/rahul-goel/fused-ssim.git
cd fused-ssim
pip install . --no-build-isolation
```

The codebase switches to fused_ssim automatically once it is installed.

## Usage

### Train

```bash
python train.py -s <path_to_scenes> -m <output_model_path> --eval
```

For indoor scenes, add `--indoor`:

```bash
python train.py -s <path_to_scenes> -m <output_model_path> --indoor --eval
```

### Full evaluation on MipNeRF-360

```bash
bash bash_scripts/run_all.sh <path_to_save>
```

This command assumes a machine with Slurm. Without Slurm, run:

```bash
python full_eval.py --mipnerf360 <path_to_mipnerf360> --output_path <path_to_save>
```

### Normal supervision

To use supervised normals, extract them first:

```bash
python extract_normals.py -s <path_to_dataset>
```

If your dataset uses a different image resolution (for example images_2 or images_4), set it with -i. More information is in the [Metric3D repository](https://github.com/YvanYin/Metric3D). Any other normal estimator also works.

### Depth supervision

Depth maps of each input image serve as priors during optimization and improve the reconstructed scenes. For real-world datasets, generate a depth map for each input image:

1. Clone [Depth Anything v2](https://github.com/DepthAnything/Depth-Anything-V2?tab=readme-ov-file#usage):
    ```
    git clone https://github.com/DepthAnything/Depth-Anything-V2.git
    ```
2. Download the weights from [Depth-Anything-V2-Large](https://huggingface.co/depth-anything/Depth-Anything-V2-Large/resolve/main/depth_anything_v2_vitl.pth?download=true) and place them under `Depth-Anything-V2/checkpoints/`.
3. Generate the depth maps:
   ```
   python Depth-Anything-V2/run.py --encoder vitl --pred-only --grayscale --img-path <path to input images> --outdir <output path>
   ```
   Store the depth maps in a folder named `depth`, next to the folders that hold the RGB images, for example `MipNeRF360/Garden/depth`.
4. Generate a `depth_params.json` file:
    ```
    python utils/make_depth_scale.py --base_dir <path to colmap> --depths_dir <path to generated depths>
    ```

The depth regularization follows the [Hierarchical 3DGS](https://repo-sam.inria.fr/fungraph/hierarchical-3d-gaussians/) paper.

### Render

```bash
python render.py -m <path_to_model>
```

To create a video:

```bash
python create_video.py -m <path_to_model> -s <path_to_scenes>
```

### Export a PLY of an optimized scene

```
python create_ply.py <output_model_path>
```

### Download optimized PLY files (+-100MB)

To run a scene in a game engine, download the <em>Garden</em> and <em>Room</em> scenes from this <a href="https://drive.google.com/drive/folders/1fHMm1-asUx8pJbKZC_3jHhBx5ZMoTDP3" target="_blank">Google Drive folder</a>. Use 4× supersampling for the best visual quality. All PLY files store only RGB colors, which costs 2 dB of PSNR on average. For the highest visual quality, use the viewer.

### Download the Unity project

For physics interactions, or to walk through the environment with a character, download the Unity project from this <a href="https://drive.google.com/drive/folders/12WHLj4nkdzafMsGnm7Otj58iWXYRQyKm?usp=sharing">Google Drive folder</a>. Use 4× supersampling for the best visual quality. All PLY files store only RGB colors, which costs 2 dB of PSNR on average. For the highest visual quality, use the viewer.

### Object extraction

First, create a mask of the objects to extract. This lightweight utility script writes a JSON file for a given image:

```bash
python annotate_points_boxes.py <Image.png>
```

The code relies on [Segment Anything Model 2 (SAM)](https://github.com/facebookresearch/sam2). Follow the instructions in that repository to install it, or install it with:

```bash
pip install 'git+https://github.com/facebookresearch/sam2.git'
```

Get the model weights:

```
./checkpoints/download_ckpts.sh 
```

To extract only the triangles of a specific object, run:

```
1. python -m segmentation.extract_images -s <path_to_scenes> -m <path_to_model> --eval 
2. python -m segmentation.sam_mask_generator_json --data_path <path_to_images> --save_path <path_to_save_masks> --json_path <path_to_json_file>
3. python -m segmentation.segment -s <path_to_scenes> -m <path_to_model> --eval --path_mask <path_to_masks> --object_id <object_id>
4. python -m segmentation.run_single_object -s <path_to_scenes> -m <path_to_model> --eval --ratio_threshold 0.90
5. python -m segmentation.create_ply <path_to_model>
```

1. Extracts the training views used for segmentation.
2. Runs SAM on each view to generate object masks.
3. Identifies which triangles belong to the selected object.
4. Loads and renders only the triangles of the object on the training views.
5. Saves the extracted triangles as a PLY file.

`--ratio_threshold` sets how confidently a triangle must be assigned to the object. Higher values render only triangles that very likely belong to it and suit object extraction. Lower values suit object removal.

## Related work

Work that led to MeshSplatting:

- [Triangle Splatting for Real-Time Radiance Field Rendering](https://trianglesplatting.github.io/)
- [3D Convex Splatting: Radiance Field Rendering with 3D Smooth Convexes](https://convexsplatting.github.io/)
- [DMesh++: An Efficient Differentiable Mesh for Complex Shapes](https://sonsang.github.io/dmesh2-project/)
- [DMesh: A Differentiable Mesh Representation](https://sonsang.github.io/dmesh-project/)
- [MiLo: Mesh-In-the-Loop Gaussian Splatting for Detailed and Efficient Surface Reconstruction](https://anttwo.github.io/milo/)

## Citation

If you use any part of this work, please cite the MeshSplatting paper:

```bibtex
@article{Held2025MeshSplatting,
title = {MeshSplatting: Differentiable Rendering with Opaque Meshes},
author = {Held, Jan and Son, Sanghyun and Vandeghen, Renaud and Rebain, Daniel and Gadelha, Matheus and Zhou, Yi and Cioppa, Anthony and G Lin, Ming C. and Van Droogenbroeck, Marc and Tagliasacchi, Andrea},
journal = {arXiv},
year = {2025}
}
```

Related work that motivated MeshSplatting:

```bibtex
@article{Held2025Triangle,
title = {Triangle Splatting for Real-Time Radiance Field Rendering},
author = {Held, Jan and Vandeghen, Renaud and Deliege, Adrien and Hamdi, Abdullah and Cioppa, Anthony and Giancola, Silvio and Vedaldi, Andrea and Ghanem, Bernard and Tagliasacchi, Andrea and Van Droogenbroeck, Marc},
journal = {arXiv},
year = {2025},
}
```

```bibtex
@InProceedings{held20243d,
title={3D Convex Splatting: Radiance Field Rendering with 3D Smooth Convexes},
  author={Held, Jan and Vandeghen, Renaud and Hamdi, Abdullah and Deliege, Adrien and Cioppa, Anthony and Giancola, Silvio and Vedaldi, Andrea and Ghanem, Bernard and Van Droogenbroeck, Marc},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year = {2025},
}
```

## License

See [`LICENSE.md`](LICENSE.md) and [`LICENSE_GS.md`](LICENSE_GS.md).

## Acknowledgements (upstream)

J. Held is funded by the F.R.S.-FNRS. The present research benefited from computational resources made available on Lucia, the Tier-1 supercomputer of the Walloon Region, infrastructure funded by the Walloon Region under the grant agreement n°1910247.

Finally, we thank Bernhard Kerbl and George Kopanas for their helpful feedback and for proofreading the paper.
