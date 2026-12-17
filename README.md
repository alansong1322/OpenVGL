<h1 align="center">OpenVGL: Multi-view Pre-training Enables<br>Efficient Visual Geometry Learning</h1>

<p align="center">
  <a href="https://www.zhongxiaocong.com/">Zhongxiao&nbsp;Cong</a><sup>1,*</sup> &emsp;&emsp;&emsp;
  <a href="https://www.linkedin.com/in/alan-z-song/">Alan&nbsp;Z.&nbsp;Song</a><sup>2,*</sup> &emsp;&emsp;&emsp;
  <a href="https://andrewowens.com/">Andrew&nbsp;Owens</a><sup>1</sup> &emsp;&emsp;&emsp;
  <a href="https://shubhtuls.github.io/">Shubham&nbsp;Tulsiani</a><sup>2</sup>
</p>

<p align="center">
  <sup>1</sup><strong><a href="https://www.cornell.edu/">Cornell&nbsp;University</a></strong> &emsp;&emsp;&emsp;&emsp;&emsp;
  <sup>2</sup><strong><a href="https://www.cmu.edu/">Carnegie&nbsp;Mellon&nbsp;University</a></strong>
</p>

<p align="center"><sup>*Equal contribution</sup></p>

<p align="center">
  <a href="https://open-vgl.github.io/"><img src="https://img.shields.io/badge/Project%20Page-76A719?style=plastic" height="20" alt="Project Page"></a>
  <a href="https://arxiv.org/abs/2612.27228"><img src="https://img.shields.io/badge/Paper-arXiv-B31B1B?style=plastic" height="20" alt="Paper on arXiv"></a>
  <a href="https://huggingface.co/open-vgl/OpenVGL"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Weights-007EC6?style=plastic" height="20" alt="Hugging Face Weights"></a>
</p>

<p align="center"><strong>⚡ TL;DR</strong> — A <strong>fully open recipe</strong> for visual geometry learning: pre-train on 4M unlabeled video clips, adapt with only 50K public 3D-labeled sequences, and match or outperform models trained on millions of 3D-labeled sequences.</p>

[![OpenVGL teaser showing RGB input views and 3D reconstructions. Open the full-resolution video.](assets/openvgl-teaser.webp)](assets/openvgl-teaser.mp4)

OpenVGL predicts camera poses, intrinsics, and dense 3D point maps from overlapping RGB images in one forward pass.

During multi-view pre-training, the backbone learns to predict dense correspondences between pairs of views. For 3D training, we replace the correspondence head with camera and geometry heads and train on 50,140 sequences from [16 public datasets](DATA.md).

We release [all three checkpoints](https://huggingface.co/open-vgl/OpenVGL/tree/v1.0.2) and **code for the full OpenVGL pipeline**, from data preparation and multi-view pre-training to 3D training and evaluation.

| What you want to do | Where to start |
| --- | --- |
| Reconstruct a scene from your own images | [Demo](#demo) |
| Train the final 3D model and confidence head | [Data preparation](DATA.md) · [3D training](training/README.md) |
| Evaluate the final model on nine benchmarks | [Evaluation](evaluation/README.md) |
| Pre-train the backbone on RGB sequences | [`pre-training` branch](https://github.com/alansong1322/OpenVGL/tree/pre-training) |
| Evaluate the backbone on the four tasks in the paper's Table 1 | [`feature-analysis` branch](https://github.com/alansong1322/OpenVGL/tree/feature-analysis) |

## Demo

Use Python 3.10 or newer. Replace `path/to/images` with a folder containing at least two overlapping views of one scene.

```bash
git clone https://github.com/alansong1322/OpenVGL.git
cd OpenVGL
python -m pip install -r requirements.txt huggingface_hub
hf download open-vgl/OpenVGL openvgl.safetensors confidence.safetensors --revision v1.0.2 --local-dir weights
python infer.py path/to/images --output scene.ply
```

Open `scene.ply` in a point cloud viewer. Use `--confidence` to change the minimum confidence (default `0.5`) or `--edge-filter` to remove points along sharp edges.

## Acknowledgements

This code builds on [DINOv2](https://github.com/facebookresearch/dinov2),
[Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3), [Pi3](https://github.com/yyfz/Pi3),
[DUSt3R](https://github.com/naver/dust3r), [CroCo](https://github.com/naver/croco),
[VGGT](https://github.com/facebookresearch/vggt), [VGGT-Ω](https://github.com/facebookresearch/vggt-omega),
[MapAnything](https://github.com/facebookresearch/map-anything) and [CUT3R](https://github.com/CUT3R/CUT3R).

## License and attribution

The original OpenVGL code is released under the [MIT License](LICENSE). All [three model checkpoints](https://huggingface.co/open-vgl/OpenVGL/blob/v1.0.2/LICENSE) are for **noncommercial use only** under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).

Third-party components and adaptations retain their own terms, including noncommercial restrictions. See the [third-party notices](licenses/NOTICES.txt), [Pi3 license](licenses/Pi3.txt), and [VGGT-Ω license](evaluation/omega/LICENSE).

## Citation

If you find our work useful, please cite:

```bibtex
@article{cong2026openvgl,
    title={OpenVGL: Multi-view Pre-training Enables Efficient Visual Geometry Learning},
    author={Cong, Zhongxiao and Song, Alan Z. and Owens, Andrew and Tulsiani, Shubham},
    journal={arXiv preprint arXiv:2612.27228},
    year={2026}
}
```
