# Source models and dataset conditions

Implementation and fine-tuning experiments: **PARK, SEHO**.

| Material | Source | Conditions and changes |
| --- | --- | --- |
| Bird photographs | CUB-200-2011, Wah et al. | Non-commercial research/education conditions and individual image copyrights; course-specific filenames/split retained |
| Model A | timm / Meta ConvNeXt V2 | Model card identifies CC BY-NC 4.0; replaced the classification head with 200 outputs and fine-tuned on course training images |
| Model B | timm / Microsoft Swin Transformer | Model card identifies MIT; replaced the classification head with 200 outputs and fine-tuned on course training images |

References:

- [CUB source and image-use notice](https://www.vision.caltech.edu/datasets/cub_200_2011/)
- [ConvNeXtV2 model card](https://huggingface.co/timm/convnextv2_base.fcmae_ft_in22k_in1k)
- [ConvNeXt V2 original implementation](https://github.com/facebookresearch/ConvNeXt-V2)
- [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)
- [Swin model card](https://huggingface.co/timm/swin_base_patch4_window7_224.ms_in22k_ft_in1k)
- [Swin original implementation and license](https://github.com/microsoft/Swin-Transformer)
- [timm](https://github.com/huggingface/pytorch-image-models)

The original dataset/model authors do not endorse this portfolio. The trained
checkpoints are released for non-commercial research/educational use with these
upstream conditions retained. Original code, pretrained weights and photographs
remain attributable to their respective authors. Downloading this project's
release does not give ownership of the original photographs.
