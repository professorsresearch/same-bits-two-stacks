# THIRD_PARTY — licenses and notices

The MIT license in [LICENSE](LICENSE) covers **this repository's code only**.
Everything below keeps its own license.

| Component | License | Where the text lives |
|---|---|---|
| Qwen3-4B-Base model weights (and the GGUF files derived from them) | Apache License 2.0 | `third_party/qwen3-4b-base-LICENSE` (copied from the model's Hugging Face repo at the pinned revision); also ships beside the weights in the weights custody record |
| llama.cpp | MIT License | Upstream repository, pinned commit `5bc3f57a4c96b5dc1e3537404643a969db190c2e` (b13065) |
| WikiText-2 dataset | CC BY-SA 3.0 | Referenced, never redistributed here: the dataset is downloaded by `scripts/fetch_data.sh` and is not committed |
| Base container images | `rocm/pytorch` and `nvidia/cuda` images carry their own terms | Docker Hub image pages; digests pinned in `docker/` |

Derived GGUF files (F16 reference, Q4_K_M, Q4_0) are redistributions of the
model under Apache-2.0: the license text and this notice travel with them
wherever they are published.
