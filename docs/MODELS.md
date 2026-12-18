# The two models of AgniLine

In the diagrams, a block with a blue and an orange edge, or a pair of blue and orange blocks, is one
set of weights that reads both dates. A circle is a join of the two dates. "ch" means channels
(feature maps). Every size and channel count was measured with forward hooks on one 512 px tile.

## AgniLine ViT

![The network of AgniLine ViT](figures/models/agniline_vit_architecture.png)

**Figure 1. AgniLine ViT.** The rows give the stride and the cell size of each level, from 30 m
(stride 1) to 960 m (stride 32).

1. **Encoder.** A fixed band remap (it has no weights) brings the bands of each date to the scale of
   the pretrained encoder,
   [Prithvi-EO-2.0-300M](https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-300M) (NASA
   and IBM). This vision transformer learned from HLS satellite images. It cuts the tile into
   patches of 16 × 16 pixels, so one tile gives 32 × 32 = 1,024 tokens of 480 m, each with 1,024
   channels. Each token can use all the other tokens of the tile.
2. **Fixed weights and LoRA.** The 304 million pretrained weights of the encoder stay fixed. Small
   low-rank adapters (LoRA, rank 8) in all 24 blocks of the encoder learn the burns.
3. **Taps and neck.** The neck takes the tokens after blocks 6, 12, 18 and 24 and makes 4 levels
   with 256 channels each: up × 4 (120 m cells), up × 2 (240 m), keep (480 m) and pool (960 m).
4. **Conv branch.** A token of 480 m is too coarse for the edge of a burn. A small convolution
   branch reads the input tile at 30, 60 and 120 m (32, 64 and 128 channels) and adds the fine
   detail.
5. **Join.** At each of the 7 levels (4 of the neck, 3 of the conv branch), the join combines the
   pre-fire features, the post-fire features and their absolute difference, |post − pre|.
6. **Decoder and head.** The U-Net decoder has blocks of 256, 128, 64, 32 and 16 channels. The head,
   a 3 × 3 convolution, gives one logit for each 30 m pixel.

One fold network has 313 million weights. Training changes 8.8 million of them (2.8 %): 3.1 million
in the 96 LoRA adapters, and 5.7 million in the new layers (the neck, the conv branch, the joins, the
decoder and the head). The 5 fold networks of the model file share the fixed encoder, so the file
holds 348 million weights.

## AgniLine CNN

![The network of AgniLine CNN](figures/models/agniline_cnn_architecture.png)

**Figure 2. AgniLine CNN.** The rows give the 5 levels of the encoder, with cells of 60 m to
960 m.

1. **Encoder.** ResNet-34, pretrained on ordinary photos (ImageNet). It starts with a 7 × 7
   convolution with stride 2, then a max-pool and 3, 4, 6 and 3 residual blocks. It reads the land
   in small windows (7 × 7, then 3 × 3 pixels) on 5 levels.
2. **Join (FC-Siam-diff).** At each level, the join subtracts the pre-fire features from the
   post-fire features (post − pre). The channel count stays the same: 64, 64, 128, 256 and 512.
3. **Decoder and head.** The U-Net decoder has blocks of 256, 128, 64, 32 and 16 channels. The head,
   a 3 × 3 convolution, gives one logit for each 30 m pixel.

One fold network has 24.4 million weights. Training changes all of them. The model file holds the 5
fold networks: 122.2 million weights.

## Model card

| | **AgniLine ViT** (default, more accurate) | **AgniLine CNN** (faster) |
|---|---|---|
| Network | Siamese vision transformer with a U-Net decoder | Siamese convolutional U-Net (FC-Siam-diff) |
| Pretrained encoder | Prithvi-EO-2.0-300M: satellite images (HLS) | ResNet-34: ordinary photos (ImageNet) |
| Weights of one fold network | 313 million; 8.8 million trained (LoRA adapters of rank 8 in all 24 blocks, and the new layers) | 24.4 million, all trained |
| Weights in the model file | 348 million: 5 fold networks that share the fixed encoder | 122.2 million: 5 fold networks |
| Input | One image before and one after the fire: Sentinel-2 bands 2, 3, 4, 8A, 11 and 12 at 30 m, in tiles of 512 × 512 pixels | The same |
| Training data | About 2,300 MTBS wildfires of 2018 to 2026 (not 2022), control pairs and 1,046 no-fire scenes. Five fold networks; the model file gives their mean logit | The same |
| Test on 398 fires of 2022 | Mean IoU 0.870, median IoU 0.971; median ASSD 53 m | Mean IoU 0.845, median IoU 0.961; median ASSD 66 m |
| No-fire scenes with a false burn | 2 of 248 | 18 of 248 |
| Time of the ENVI tool on the supplied First Point images: NVIDIA RTX 5070 Ti, CPU | 55 s, 333 s | 24 s, 32 s |
| Model file for ENVI | `AgniLine_ViT_v1.0.0.envi.onnx`, 1.41 GB | `AgniLine_CNN_v1.0.0.envi.onnx`, 0.49 GB |
| Intended use | Map the burn perimeter of a wildfire in the United States from one clear pre-fire and one clear post-fire Sentinel-2 image (the best choice of the two). Check the result by eye before you use it | The same, when speed or little memory matters. Also run it when you expect a narrow burn (see Known limits) |
| License | The code is MIT. The model file contains the Prithvi-EO-2.0-300M weights (NASA and IBM), which are under Apache-2.0 ([text](../LICENSES/Apache-2.0.txt)). We added LoRA adapters and new layers, and exported the networks to ONNX | MIT, with the code |
| Known limits | Lower accuracy in eastern forests: mean IoU 0.741 on the 71 test fires of the Eastern Temperate Forests (EPA Level I ecoregion), against 0.870 on all 398. May miss narrow burns where the vegetation is green again. See [Limitations](../README.md#limitations) | Eastern Temperate Forests: mean IoU 0.707 on the same 71 fires, against 0.845 on all 398. 18 of 248 no-fire scenes with a false burn. See [Limitations](../README.md#limitations) |

The model files are in the release
[v1.0-submission](https://github.com/ThCasteel/AgniLine/releases/tag/v1.0-submission). The
weights of Prithvi-EO-2.0-300M are under the Apache-2.0 license ([text](../LICENSES/Apache-2.0.txt)).
