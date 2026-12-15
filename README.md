# ComfyUI-Nuva

Official **ComfyUI V3** custom node pack for [Nuva Platform](https://platform.nuvalab.ai) — idiomatic per-model nodes for asynchronous text-to-video (`T2V`), image-to-video (`I2V`), and multimodal reference-to-video (`Ref2V`) generation with synchronized native audio, first-run API-key setup UX, and cancel-on-interrupt billing protection.

## Features

- **Idiomatic Per-Model ComfyUI V3 Nodes (`comfy_entrypoint`):** Dedicated `MiniMax H3 Video (Nuva)` and `MiniMax H3 Turbo Video (Nuva)` async nodes with live progress updates, per-take UI summaries showing settled USD cost, and native ComfyUI `VIDEO` output.
- **Dynamic Multimodal Reference Sockets (`io.Autogrow`):** Connect ComfyUI `IMAGE` (`ref_images`, up to 9), `AUDIO` (`ref_audios`, up to 3), and `VIDEO` (`ref_videos`, up to 3; 12 total references max) directly — each group starts compact at 1 optional slot and grows automatically as you wire references, uploading once via presigned URLs and reusing them across all takes in a batch.
- **Zero-Leak BYOK API Key Setup:** No API key text box on any node — keys never leak into saved workflow `.json` files or PNG EXIF metadata. When no key is configured yet, Nuva nodes display a one-click **`Set up Nuva API Key →`** button that opens **ComfyUI Settings -> Nuva** and disappears automatically once saved. Server-side keys are stored with `0600` permissions outside ComfyUI's public `/userdata` directory (and file storage is disabled in `--multi-user` mode).
- **Cancel-on-Interrupt:** Clicking ComfyUI **Interrupt** cancels active and in-flight jobs via `POST /v1/jobs/{job_id}/cancel` with confirmation retries and surfaces any unconfirmed cancellation with the job ID.
- **Parallel Multi-Take Batches:** Generate `1–4` parallel takes with staggered seeds (`seed .. seed + batch_size - 1`), reusing uploaded reference media across all takes and preserving succeeded takes and billing details on partial failure.
- **Native ComfyUI Video Pipeline:** Outputs standard ComfyUI `VIDEO` compatible with built-in `SaveVideo` and `GetVideoComponents` (for frame/audio post-processing with VHS, RIFE, or upscalers).

## Installation

### Option 1: ComfyUI Manager / Comfy Registry

Search for **ComfyUI-Nuva** (`nuva-lab`) in ComfyUI Manager or install via `comfy-cli`:

```bash
comfy node install comfyui-nuva
```

### Option 2: Manual Install

Clone into your ComfyUI `custom_nodes` directory and install `requirements.txt`:

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/Nuva-Lab/ComfyUI-Nuva.git
pip install -r ComfyUI-Nuva/requirements.txt
```

> `numpy` and `Pillow` are already included with ComfyUI.

## API Key Setup (BYOK — Zero Workflow Leaks)

Create an API key in the Nuva Platform dashboard: **[https://platform.nuvalab.ai/dashboard/keys](https://platform.nuvalab.ai/dashboard/keys)**.

Configure your key using either of two secure server-side methods (priority order):

1. **Environment Variable (highest priority — recommended for multi-user servers):**
   ```bash
   export NUVA_API_KEY="your-nuva-api-key"
   ```
   Optional endpoint override: `NUVA_API_BASE_URL` (defaults to `https://api.nuvalab.ai`).

2. **ComfyUI Settings UI (single-user server-side file):**
   Click **`Set up Nuva API Key →`** on any Nuva node (or open **Settings -> Nuva -> Nuva Platform API Key (Server-Side)**), paste your key, and click **Save**.
   The key is written privately outside ComfyUI's public `/userdata` directory (`folder_paths.get_system_user_directory("nuva")/nuva_api_key.json`, or `~/.config/comfyui-nuva/nuva_api_key.json` standalone) with strict `0600` permissions. The browser API returns masked status only (never the raw key). In ComfyUI `--multi-user` mode, shared file-backed storage is disabled so users cannot overwrite or bill another user's key.

## Nodes

| Node | Node ID | Purpose | Key Inputs | Outputs |
|---|---|---|---|---|
| **MiniMax H3 Video (Nuva)** | `NuvaMiniMaxH3Video` | Flagship async T2V / I2V / Ref2V video generation with native audio (`minimax-h3`) | `prompt`, `resolution` (`768p`/`480p`), `aspect_ratio`, `seconds` (`5–15`), `audio`, `seed`, `batch_size` (`1–4`), optional dynamic `ref_images` (up to 9 `IMAGE`), `ref_audios` (up to 3 `AUDIO`), `ref_videos` (up to 3 `VIDEO`; 12 total max) | `video` (`VIDEO`), `video_urls` (JSON `STRING`), `job_ids` (JSON `STRING`), `total_cost_usd` (`FLOAT`) |
| **MiniMax H3 Turbo Video (Nuva)** | `NuvaMiniMaxH3TurboVideo` | Fast, lower-cost async T2V / I2V / Ref2V video generation with native audio (`minimax-h3-turbo`) | `prompt`, `resolution` (`768p`/`480p`), `aspect_ratio`, `seconds` (`5–15`), `audio`, `seed`, `batch_size` (`1–4`), optional dynamic `ref_images` (up to 9 `IMAGE`), `ref_audios` (up to 3 `AUDIO`), `ref_videos` (up to 3 `VIDEO`; 12 total max) | `video` (`VIDEO`), `video_urls` (JSON `STRING`), `job_ids` (JSON `STRING`), `total_cost_usd` (`FLOAT`) |

## Example Workflows

Ready-to-import ComfyUI workflows live in [`workflows/`](./workflows) (zero API keys embedded):

1. [`workflows/01_t2v_minimax_h3.json`](./workflows/01_t2v_minimax_h3.json) — Text-to-Video with `NuvaMiniMaxH3Video` -> `SaveVideo`
2. [`workflows/02_i2v_reference_image.json`](./workflows/02_i2v_reference_image.json) — Image-to-Video with `LoadImage` -> `NuvaMiniMaxH3Video` -> `SaveVideo`
3. [`workflows/03_ref2v_multimodal.json`](./workflows/03_ref2v_multimodal.json) — Multimodal Ref2V with `LoadImage` + `LoadAudio` + `LoadVideo` -> `NuvaMiniMaxH3Video` -> `SaveVideo` & built-in `GetVideoComponents`
4. [`workflows/04_batch_4takes_comparison.json`](./workflows/04_batch_4takes_comparison.json) — 4-take staggered-seed batch with `NuvaMiniMaxH3TurboVideo` -> `SaveVideo`

## Links, Pricing & Privacy

- **API Keys:** [https://platform.nuvalab.ai/dashboard/keys](https://platform.nuvalab.ai/dashboard/keys)
- **Billing & Credits:** [https://platform.nuvalab.ai/dashboard/billing](https://platform.nuvalab.ai/dashboard/billing)
- **Pricing:** [https://platform.nuvalab.ai/pricing](https://platform.nuvalab.ai/pricing)
- **Documentation:** [https://platform.nuvalab.ai/docs](https://platform.nuvalab.ai/docs)
- **Service Status:** [https://status.nuvalab.ai](https://status.nuvalab.ai)
- **Data Policy:** No Foundation-Model Training by Default (Paid API).
- **Corporate Entity:** Nuva Lab, Inc.

## License

MIT — see [LICENSE](./LICENSE).
