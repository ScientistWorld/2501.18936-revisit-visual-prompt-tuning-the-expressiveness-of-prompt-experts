# Paper's Method

## Key Contribution

The paper proposes Visual Adaptive Prompt Tuning (VAPT), a parameter-efficient adaptation method for vision transformers. Instead of using the same learned prompt tokens for every image, VAPT generates prompt experts conditioned on each input image's intermediate patch-token features.

## Approach

The pretrained ViT backbone is frozen. Prompt tokens are inserted into transformer blocks after the class token and before patch tokens, and only the prompt machinery plus the classification head are trained.

For adaptive blocks, VAPT forms prompts from the current image-token sequence. It applies an independent layer normalization, reshapes patch tokens back to the spatial grid, uses a channel-wise spatial convolution whose kernel is shared across channels, projects the resulting spatial features into a fixed number of prompt tokens, and maps those prompt features through a shared lightweight MLP. The generated prompts replace the previous block's prompts before the next transformer block is evaluated. The first block uses static prompts in the released implementation.

The paper equations present the final feature projector as a two-layer ReLU MLP. The released implementation applies this projector residually and starts adaptive prompt generation after an initial static prompt block; this reproduction follows that released implementation detail.

## Main Claims

- **Primary claim**: input-conditioned prompt experts improve downstream classification accuracy over static visual prompt tuning.
- **Constraint claim**: the improvement is achieved with fewer trainable prompt parameters and very small additional compute overhead.
- **Secondary claims**: adaptive prompts are especially helpful in low-data regimes and improve average results across VTAB and fine-grained visual classification benchmarks.

## Reproduction in this gym

- Backbone: timm `vit_base_patch16_224`, supervised ImageNet-21k weights, frozen (85.8M).
- Data: VTAB-1k-style CIFAR-100, 1,000 training images (800/200 split for the grid search),
  32x32 images resized to 224 with ImageNet normalisation, no augmentation (VTAB protocol).
- VAPT settings from the released code's CIFAR-100 example: 10 prompt tokens, static prompts in
  block 1 and adaptive prompts in blocks 2-12, channel-wise kernel K=2, projector width r=8,
  prompt dropout 0.1; classification head on the [CLS] token. 132,508 trainable values (0.154%).
- VPT-Deep baseline: 10 static prompts in each of the 12 blocks, 169,060 values (0.197%).
- Recipe (paper Sec. 6.1 / App. D): SGD momentum 0.9, batch 64, lr scaled by batch/256,
  10-epoch linear warm-up then cosine decay, 100 epochs, lr x weight-decay grid on the 800/200
  split, final model trained on all 1,000 images with 3 seeds (42, 44, 82).
- Code: `method/prompt_vit.py` (models), `method/train.py` (one run), `method/run_method.py`
  (grid search, final runs, artifact).
