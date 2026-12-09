# Data and model access

## Chart archive

The project uses the Global subset of Gonzalo López Gil's [Spotify Charts Daily Updated](https://www.kaggle.com/datasets/gonzalopezgil/spotify-charts-daily-updated), frozen as the supplied v173 archive. Its coverage is 1 January 2017 to 20 November 2026. The supplied notice records CC BY-SA 4.0. The project retains the original notice and distinguishes the frozen Global subset from the current upstream dataset. A fresh download from Kaggle may differ.

| Artifact | SHA-256 |
| --- | --- |
| `Spotify_expanded_v173.zip` | `9f4da1e63c5d572a63742412a74dd95290b65ecd4601c1f88fe7e659aff43834` |
| `tabicl-classifier-v2-20260212.ckpt` | `bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0` |

The chart archive and original Bonus inputs are included in both coursework packages. The original seven input hashes are in [Bonus r1's input manifest](../Bonus/release/inputs.json). The public companion uses a smaller, reviewed scope. To reproduce exact original results from that companion, use an authorized copy of a coursework package rather than substituting an evolving chart dataset.

## Models

[TabM source](https://github.com/yandex-research/tabm) and [TabICLv2 source](https://github.com/soda-inria/tabicl) are credited separately from the project. The [official TabICLv2 v2 classifier checkpoint](https://huggingface.co/jingang/TabICL/blob/main/tabicl-classifier-v2-20260212.ckpt) carries BSD-3-Clause in its model listing. The coursework bundles retain the associated notices. The Full Research Edition contains the exact checkpoint. Submission restores it on demand.

From the root of an extracted Submission Edition, run:

```text
python repro/restore_checkpoint.py
```

The command downloads `tabicl-classifier-v2-20260212.ckpt` from the [pinned official revision](https://huggingface.co/jingang/TabICL/resolve/4dcd344ece2c00be9e831fdd35bed57b5ad83e19/tabicl-classifier-v2-20260212.ckpt) and verifies **110,368,038 bytes** and the SHA-256 listed above before installing it. Alternatively, use the official download or extract the checkpoint from an authorized Full Research Edition, then let the script verify and place it:

```text
python repro/restore_checkpoint.py --local-file path/to/tabicl-classifier-v2-20260212.ckpt
```

Acceptance verified both routes independently. The offline test restored the checkpoint from the Full Research Edition and then replayed Bonus. The direct network test fetched the pinned official file from an empty model directory and matched its byte count and SHA-256.
