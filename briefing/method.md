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
