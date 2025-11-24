# VAR-comix: Visual Autoregressive Modeling for Comix (single panel generation)
<div align="center">


[![huggingface dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-comix%20v0.1-yellow)](https://huggingface.co/datasets/emanuelevivoli/comix-v0_1-pages)

<div>
  <p align="center" style="font-size: larger;">
    <strong>Work in progress, models soon to be released</strong>
  </p>
</div>

</div>


## How it works?

The input tokens are from a VQ-VAE, which is a learned tokenizer that maps the image to a discrete space.
The VQ-VAE vocabulary has powerfull tokens, able to represent comics panels at a sufficient level of details.

<br>
<p align="center">
<img src="assets/vqvae_recon_1.png" width=30%>&nbsp<img src="assets/vqvae_recon_2.png" width=30%>&nbsp<img src="assets/vqvae_recon_3.png" width=30%>
<p>
<br>

However, as you can see, text is not well represented and the VQ-VAE vocabulary is not able to capture salient details in comics, such as character faces and expressions.


## Results

### Early results (VAL)

<p align="center">
<img src="assets/val/ep3599_id41.png" width=30%>&nbsp<img src="assets/val/ep4119_id2.png" width=30%>
<p>

<br>

But the model is learning well, which is visible in the training reconstructed images. For these runs, we have only been using 1/20 of the whole `comix-v0_1-pages` dataset.

### Early results (train)


<p align="center">
Ep. 3k
<br>
<img src="assets/train/ep3599_id20.png" width=30%>&nbsp<img src="assets/train/ep3599_id21.png" width=30%>&nbsp<img src="assets/train/ep3599_id26.png" width=30%>
<p>

<p align="center">
Ep. >4k
<br>
<img src="assets/train/ep4109_id11.png" width=30%>&nbsp<img src="assets/train/ep4119_id26.png" width=30%>
<p>

### Hard convergence

For some runs, the starting point is so important that the model do not converge and generates bad images from the beginning to the end.
<p align="center">
Ep. 66
<br>
<img src="assets/val/broken_ep66_id12.png" width=30%>&nbsp<img src="assets/val/broken_ep66_id20.png" width=30%>
<p>

<br>

<p align="center">
Ep. 200-400
<br>
<img src="assets/val/broken_ep200_id6.png" width=30%>&nbsp<img src="assets/val/broken_ep399_id30.png" width=30%>
<p>

### Issues and TODOs

The previous results show some issues with the model, such as:
- random crop of the panel, should makes the learning robust but there is no information on the panel size/crop, which makes the model generating blurred images;
- characters faces and text is a problem of the VQ-VAE, not of the model itself (see above);
- the model has also visual features as input (clip-large), we need to remove them from the input to the model;
- model runs crashed with >32 nodes (4xA100 each);
- training is slow, I have re-built the dataset as tar-based webdataset for speed performances (need to quantify the speed improvement - `seems >3x faster`);
- model inference is slow, even with `flash-attn` and `xformer` - need to be fixed.

## Model Architecture

Visual Autoregressive Modeling (VAR) re-structures text-to-image generation as an autoregressive learning of images features tokens, represented as VQ-VAE tokens.
Moreover, the image features are processed (decomposed/reconstructed) in a coarse-to-fine manner, "next-scale prediction" or "next-resolution prediction", diverging from the standard raster-scan "next-token prediction".

<p align="center">
<img src="assets/var_diff.png" width=93%>
<br>
<img src="assets/var_teaser.png" width=93%>
<p>

In this project, we apply the same architecture to comics panels generation, adapting input to multiple textual and image features, and adapting the architecture to work with variable input length, while using `flash-attention` and `xformer` for faster training and inference.


## Dataset

For this project, we biult the larger CoMix dataset up to date, comprehending >900k images, >20k books, and a total of >6M panel images with captions (from Molmo-72B).

The dataset is available at [Huggingface](https://huggingface.co/datasets/emanuelevivoli/comix-v0_1-pages). The corresponding "book-metadata" dataset is available at [Huggingface](https://huggingface.co/datasets/emanuelevivoli/comix-v0_1-books).


## Installation

1. Install `torch>=2.0.0`.
2. Install other pip packages via `pip3 install -r requirements.txt`.
3. Download and prepare the [CoMix-v0_1-pages](https://huggingface.co/datasets/emanuelevivoli/comix-v0_1-pages) dataset
    <details>
    <summary> assume the CoMix-v0_1-pages is in `/path/to/comix-v0_1-pages`. It should be like this:</summary>

    ```
    /path/to/comix-v0_1-pages/:
        train-tar-00000.tar ...
        val-tar-00000.tar ...
    ```
   **NOTE: The arg `--data_path=/path/to/comix-v0_1-pages` should be passed to the training script.**
   You also need to specify the arg `--type=panels` to the training script.
    </details>

5. (Optional, but recommended) install and compile `flash-attn` and `xformers` for faster attention computation. Our code will automatically use them if installed. See [models/basic_var.py#L15-L31](models/basic_var.py#L15-L31).


## License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Citation
If our work assists your research, feel free to give us a star ⭐ or cite us using:
```
@misc{var-comix,
      title={VAR-comix: Visual Autoregressive Modeling for comics panel generation}, 
      author={Emanuele Vivoli},
      year={2025},
      note={https://github.com/emanuelevivoli/VAR-comix}
}
```