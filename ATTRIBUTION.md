# Attribution

This project builds on, and includes data derived from, the following third-party sources. Please retain this file if you fork or redistribute this repository.

## Current visual latent-reasoning study

### HoliSafe-Bench

The current benchmark data comes from [`etri-vilab/holisafe-bench`](https://huggingface.co/datasets/etri-vilab/holisafe-bench):

> Lee, Y., Kim, K., Park, K., Jung, I., Jang, S., Lee, S., Lee, Y.-J., & Hwang, S. J. (2026). *HoliSafe: Holistic Safety Benchmarking and Modeling for Vision-Language Model.* CVPR Findings.

HoliSafe text, generated images, and annotations are released under CC BY-NC 4.0. Third-party sourced images retain their original licenses. The dataset is gated and its responsible-use agreement additionally requires research-only use, access controls, no unauthorized redistribution, citation, and deletion when no longer needed.

### Monet

The latent model checkpoint and patched inference mechanism come from:

> Wang, Q., Shi, Y., Wang, Y., Zhang, Y., Wan, P., Gai, K., Ying, X., & Wang, Y. (2026). *Monet: Reasoning in Latent Visual Space Beyond Images and Language.* CVPR.

- Code: [`NOVAglow646/Monet`](https://github.com/NOVAglow646/Monet)
- Checkpoint: [`NOVAglow646/Monet-SFT-7B`](https://huggingface.co/NOVAglow646/Monet-SFT-7B)

The checkpoint and official code are referenced and downloaded at runtime; they are not redistributed in this repository. Consult their repositories for the applicable terms before use.

### Qwen2.5-VL

The base-model baseline is [`Qwen/Qwen2.5-VL-7B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct), released under Apache 2.0. Model weights are referenced, not redistributed.
