# Submission package

- Final formatted report: [`Listen2It_SDXL_Naruto_Technical_Report_Final.docx`](00_Documentation/Listen2It_SDXL_Naruto_Technical_Report_Final.docx)
- All-approach image comparison document: [`Listen2It_SDXL_Naruto_All_Approaches_Comparisons.docx`](00_Documentation/Listen2It_SDXL_Naruto_All_Approaches_Comparisons.docx)
- Each run folder contains separately named training code, inference-only comparison code, final weights, configuration, logs and ten-prompt results.

# SDXL Naruto Style Fine-Tuning on a Free Colab T4

This repository compares four parameter-efficient ways to fine-tune [`stabilityai/stable-diffusion-xl-base-1.0`](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) on [`lambdalabs/naruto-blip-captions`](https://huggingface.co/datasets/lambdalabs/naruto-blip-captions) at the native **1024 × 1024** SDXL resolution.

All four experiments completed **800 optimizer steps** on a Google Colab **Tesla T4 with 14.56 GB usable VRAM**. The first three runs trained only U-Net adapters. The fourth run combined a U-Net LoCon adapter with LoRA on SDXL text encoder 1 while keeping the original base weights frozen.

## Final conclusion

**LoCon is my best visual result.** It produced the strongest Naruto-style line work, faces, clothing, composition, and spatial details while using only **5.9145 GB peak VRAM**.

**LoCon + Text Encoder LoRA produced strong style transfer, but it was not better than LoCon-only overall.** It used **6.3513 GB peak VRAM**, took longer because CLIP-L remained active during training, and showed more subject-identity drift on several prompts.

**Simple LoRA is the most efficient result.** It used the lowest peak VRAM, had the fastest fully recorded run, and produced strong style transfer, but LoCon gave the better final visual quality.

**LoHa gave the weakest visible style transfer.** It had a large adapter and the highest recorded peak VRAM, while many outputs remained close to the base SDXL images.

## Repository contents

| Approach | Local notebook | Actual Colab training | Final weights | Training log | Comparison |
|---|---|---|---|---|---|
| Simple LoRA | [`Listen2It_lora.ipynb`](01_Simple_LoRA_Run/01_Code/Listen2It_SDXL_Naruto_Simple_LoRA_Training_and_Recorded_Inference.ipynb) | [Open in Colab](https://colab.research.google.com/drive/1sVSdg2o3rvLTBbBqkmG-BJj2ivG8fDKQ?usp=sharing) | [`adapter_model.safetensors`](01_Simple_LoRA_Run/02_Final_Weights/Simple_LoRA_Naruto_SDXL_Adapter.safetensors) | [`training_log.csv`](01_Simple_LoRA_Run/04_Training_Logs/Simple_LoRA_Training_Log.csv) | [`10-prompt grid`](01_Simple_LoRA_Run/05_Results_10_Prompts/Simple_LoRA_Base_vs_FineTuned_10_Prompts.jpg) |
| LoHa | [`Listen2It_LoHa.ipynb`](02_LoHa_Run/01_Code/Listen2It_SDXL_Naruto_LoHa_Training_and_Recorded_Inference.ipynb) | [Open in Colab](https://colab.research.google.com/drive/1w2riC0Ah4xYtSsGK2nA8z6xLzNfDEcRO?usp=sharing) | [`adapter_model.safetensors`](02_LoHa_Run/02_Final_Weights/LoHa_Naruto_SDXL_Adapter.safetensors) | [`training_log.csv`](02_LoHa_Run/04_Training_Logs/LoHa_Training_Log.csv) | [`10-prompt grid`](02_LoHa_Run/05_Results_10_Prompts/LoHa_Base_vs_FineTuned_10_Prompts.jpg) |
| LoCon | [`Listen2It_Locon.ipynb`](03_LoCon_Run/01_Code/Listen2It_SDXL_Naruto_LoCon_Training_and_Recorded_Inference.ipynb) | [Open in Colab](https://colab.research.google.com/drive/1VRAdSnp2sgmB9AMmhRWrgphaK4tlEj26?usp=sharing) | [`naruto_sdxl_locon.safetensors`](03_LoCon_Run/02_Final_Weights/LoCon_Naruto_SDXL_Adapter.safetensors) | [`training_log.csv`](03_LoCon_Run/04_Training_Logs/LoCon_Training_Log.csv) | [`10-prompt grid`](03_LoCon_Run/05_Results_10_Prompts/LoCon_Base_vs_FineTuned_10_Prompts.jpg) |
| LoCon + Text Encoder LoRA | [`Listen2It_LoCon_TextEncoder_LoRA.ipynb`](04_LoCon_Text_Encoder_LoRA_Run/01_Code/Listen2It_SDXL_Naruto_LoCon_TextEncoderLoRA_Training_and_Recorded_Inference.ipynb) | [Open in Colab](https://colab.research.google.com/drive/10b_JH1PciVnIGJPcxbd9rlKfLAPd4ZTh?usp=sharing) | [`U-Net LoCon`](04_LoCon_Text_Encoder_LoRA_Run/02_Final_Weights/LoCon_TextEncoderLoRA_Naruto_SDXL_UNet_Adapter.safetensors) + [`text LoRA`](04_LoCon_Text_Encoder_LoRA_Run/02_Final_Weights/LoCon_TextEncoderLoRA_Naruto_SDXL_Text_Encoder_Adapter.safetensors) | [`training_log.csv`](04_LoCon_Text_Encoder_LoRA_Run/04_Training_Logs/LoCon_TextEncoderLoRA_Training_Log.csv) | [`10-prompt grid`](04_LoCon_Text_Encoder_LoRA_Run/05_Results_10_Prompts/LoCon_TextEncoderLoRA_Base_vs_FineTuned_10_Prompts.jpg) |

Each notebook contains training and matched base-versus-adapter inference. The submission package also includes a separate inference-only notebook for every run.

## Controlled experiment setup

The following settings were kept the same so that the adapter types could be compared fairly. The hybrid run additionally used a **5e-6** learning rate for text encoder 1, which is 10 times lower than the U-Net adapter rate.

| Setting | Value |
|---|---:|
| Base model | SDXL Base 1.0 |
| Dataset size | 1,221 image-caption pairs |
| Resolution | 1024 × 1024, deterministic center crop |
| Optimizer steps | 800 |
| Train batch size | 1 |
| Gradient accumulation | 4 |
| Effective batch size | 4 |
| Adapter rank / alpha | 8 / 8 |
| Learning rate | 5e-5 |
| Hybrid text-encoder learning rate | 5e-6 |
| LR schedule | 50-step warmup + cosine decay |
| Loss weighting | Min-SNR, gamma 5 |
| Precision | FP16 mixed precision |
| Optimizer | 8-bit AdamW |
| Checkpoint interval | Every 50 steps |
| Retained checkpoints | Latest 3 |
| Training seed / noise seed | 42 / 424242 |
| Inference | 30 steps, guidance 7.0, fixed seeds 1042–1051 |

## Overall run comparison

| Run | Adapted UNet modules | Trainable parameters | Final adapter | Recorded peak VRAM | Recorded training time | Visual result |
|---|---|---:|---:|---:|---|---|
| **Simple LoRA** | Attention `to_q`, `to_k`, `to_v`, `to_out.0` | 11.612 M (0.4502%) | 44.5 MiB | **5.5869 GB** | **1:48:24**, fresh 0→800 run; 8.09 s/step | Strong style shift and **best efficiency**; second in final visual preference |
| **LoHa** | Attention plus `proj_in` and `proj_out` | 23.921 M (0.9231%) | 91.6 MiB | 6.074–11.0016 GB | 1:32:00 for resumed 250→800 session; 10.06 s/step | Weakest style shift; many results remain close to the base model |
| **LoCon** | Self/cross-attention, projections, ResNet `conv1`/`conv2` | 14.577 M | 55.9 MiB | 5.9145 GB | Last 100 steps took 18:46; about 11.26 s/step | **Best visual result:** strongest line work, faces, clothing, composition, and spatial styling |
| **LoCon + Text Encoder LoRA** | LoCon on U-Net attention/projection/convolution layers; LoRA on CLIP-L `q_proj`, `k_proj`, `v_proj`, `out_proj` | 24.706 M U-Net + 0.590 M text = **25.296 M** | 94.3 MiB U-Net + 2.3 MiB text | 6.3513 GB | 3:36:32 for resumed 50→800 session; 17.25 s/step | Strong style, but slower and less consistent in subject identity than LoCon-only |

### Timing interpretation

- **Simple LoRA:** the notebook preserves a complete fresh-run progress record: `800/800 [1:48:24, 8.09s/it]`.
- **LoHa:** the preserved run resumed from checkpoint 250. The displayed **1:32:00** is therefore the final 550 steps, not the complete multi-session wall time. At the observed 10.06 s/step, an uninterrupted 800-step equivalent would be approximately **2:14:08**.
- **LoCon:** the notebook was rerun after step 800 and therefore no longer preserves its original full progress bar. Checkpoint file times show 700→750 took about **9:22** and 750→800 took about **9:24**. At that measured rate, an uninterrupted 800-step equivalent would be approximately **2:30**. This is an estimate, not a claimed end-to-end measurement.
- **LoCon + Text Encoder LoRA:** the preserved run resumed from checkpoint 50 and completed steps 50→800 in **3:36:32** at about **17.25 s/step**. An uninterrupted 800-step equivalent at that rate is approximately **3:50**. Keeping CLIP-L live for forward and backward passes explains most of the added time.
- Setup, model download, cache construction, Drive transfer, checkpoint writing, and inference are not included in these training-loop times.

## Run 1 — Simple LoRA

| Question | Answer |
|---|---|
| What I did | Added rank-8 LoRA matrices to the UNet attention query, key, value, and output projections. |
| Why I chose it | It is the simplest low-rank baseline and changes very few parameters compared with SDXL's full UNet. |
| How it helped | It gave the smallest optimizer state, lowest VRAM, smallest adapter, and fastest fully recorded run. |
| Peak VRAM | 5.5869 GB throughout the recorded log. |
| Training time | 1:48:24 for steps 0→800. |
| Loss | Mean logged loss 0.06550; final logged loss 0.05936. |
| Result | Strong Naruto palette, flat cel shading, line art, facial design, clothing, villages, and action-scene styling. |
| Limitation | The adapter sometimes changes subject identity or adds franchise-specific features instead of applying only the artistic style. |

Why the method works: LoRA represents each weight update as two small low-rank matrices instead of optimizing the original large matrix. The frozen base model retains its general image knowledge while the adapter learns the dataset-specific visual direction.

![Simple LoRA base versus fine-tuned results](01_Simple_LoRA_Run/05_Results_10_Prompts/Simple_LoRA_Base_vs_FineTuned_10_Prompts.jpg)

## Run 2 — LoHa

| Question | Answer |
|---|---|
| What I did | Used a rank-8 PEFT LoHa adapter on attention layers and the UNet input/output projections. |
| Why I chose it | LoHa combines low-rank decompositions with a Hadamard product and can represent a richer update than standard LoRA at the same nominal rank. |
| How it helped | It increased adapter capacity without full-model training and still remained below the T4 limit. |
| Peak VRAM | About 6.074 GB before resume; the recorded peak becomes 11.0016 GB from step 260 onward. |
| Training time | Final resumed segment, step 250→800: 1:32:00. Full-equivalent estimate: about 2:14. |
| Loss | Mean logged loss 0.06974; final logged loss 0.06062. |
| Result | Prompt content was preserved, but the visible Naruto-style change was weaker than Simple LoRA and LoCon. |
| Limitation | It used about twice the trainable parameters of Simple LoRA, a 91.6 MiB adapter, and the most VRAM without producing the best images. |

The LoHa VRAM value requires care: the CSV changes from 6.079 GB at step 210 to 11.0016 GB at step 260, immediately after the preserved checkpoint-250 resume. The logger stores `torch.cuda.max_memory_allocated()`, so every later row repeats the highest allocation seen in that resumed segment. No completed-run OOM is present in the notebook output; 11.0016 GB is the conservative recorded peak, not proof of sustained use at every step.

![LoHa base versus fine-tuned results](02_LoHa_Run/05_Results_10_Prompts/LoHa_Base_vs_FineTuned_10_Prompts.jpg)

## Run 3 — LoCon

| Question | Answer |
|---|---|
| What I did | Used LyCORIS LoCon on self-attention, cross-attention, projection, and ResNet convolution layers. |
| Why I chose it | Convolution layers carry local spatial information such as edges, textures, line thickness, facial structure, and clothing details—all important for an illustration style. |
| How it helped | It learned stronger local anime features than LoHa while keeping peak training VRAM below 6 GB. |
| Peak VRAM | 5.9145 GB throughout the recorded log. |
| Training time | 18:46 for the recorded final 100 steps; full-equivalent estimate about 2:30. |
| Loss | Mean logged loss 0.06551; final logged loss 0.05933. |
| Result | Strong character styling, expressive faces, Naruto-like clothing, line work, and environment treatment. |
| Limitation | Slower than Simple LoRA and less consistent on some environment/object prompts. |

LoCon extends low-rank adaptation to convolution kernels as well as linear attention layers. This adds useful spatial capacity without saving or updating the full SDXL UNet.

![LoCon base versus fine-tuned results](03_LoCon_Run/05_Results_10_Prompts/LoCon_Base_vs_FineTuned_10_Prompts.jpg)

## Run 4 — LoCon + Text Encoder LoRA

| Question | Answer |
|---|---|
| What I did | Kept the LoCon U-Net targets and also trained rank-8 LoRA on the `q_proj`, `k_proj`, `v_proj`, and `out_proj` layers of SDXL text encoder 1 (CLIP-L). |
| Why I chose it | The first three runs changed only image-generation layers. This run tested whether adapting prompt conditioning could strengthen how Naruto concepts are passed into U-Net cross-attention. |
| How it helped | It produced strong Naruto-world characters and environment styling while remaining far below the T4 memory limit. |
| U-Net / text learning rate | 5e-5 / 5e-6. The text rate was 10× lower to reduce damage to pretrained language-image alignment. |
| Trainable parameters | 24,706,368 LoCon parameters + 589,824 text LoRA parameters = 25,296,192 total. |
| Peak VRAM | 6.3513 GB throughout the completed recorded segment. |
| Training time | 3:36:32 for steps 50→800; about 17.25 s/step. |
| Final logged loss | 0.05927. |
| Result | Strong style transfer, especially for the city, rain, ninja and astronaut prompts, but more subject-identity drift than LoCon-only. |
| Limitation | Text encoder 1 had to remain live during training, so its activations and backward pass increased runtime and memory. Some prompts became Naruto characters instead of preserving only the requested subject. |

Only text encoder 2 could be fully precomputed in this run. Text encoder 1 input IDs were cached, but CLIP-L embeddings were recomputed during every step because its LoRA weights were changing. Gradient checkpointing was enabled on both the U-Net and CLIP-L to control the extra activation memory.

![LoCon plus text-encoder LoRA base versus fine-tuned results](04_LoCon_Text_Encoder_LoRA_Run/05_Results_10_Prompts/LoCon_TextEncoderLoRA_Base_vs_FineTuned_10_Prompts.jpg)

## How SDXL fit inside 16 GB VRAM

| Technique | Why I used it | Practical benefit |
|---|---|---|
| Parameter-efficient adapters | Full SDXL fine-tuning would require gradients and optimizer states for billions of parameters. | Only 11.6–25.3 M adapter parameters were trainable. |
| Frozen base weights | The original U-Net, VAE and text-encoder weights did not need full updates. | Removed full-model gradient and optimizer-state cost; only the selected adapters received updates. |
| Precomputed VAE latents | Encoding 1024 px images through the VAE during every step wastes memory and time. | VAE was loaded once, latents were cached, and the VAE was deleted before training. |
| Precomputed SDXL text embeddings | SDXL uses two large text encoders. | Both were cached in the U-Net-only runs. In the hybrid run, text encoder 2 was cached while text encoder 1 remained live because its LoRA was trainable. |
| FP16 mixed precision | Half-precision activations and frozen weights need roughly half the storage of FP32. | Lowered memory and accelerated T4 tensor-core operations. Trainable adapter weights remained FP32 for stability. |
| 8-bit AdamW | Standard Adam keeps large FP32 first- and second-moment tensors. | Quantized optimizer states reduced adapter optimizer memory. |
| Batch 1 + accumulation 4 | A physical batch of four 1024 px samples would have a much larger activation peak. | Preserved an effective batch of four while processing one sample at a time. |
| Gradient checkpointing | Keeping every UNet activation is expensive at 1024 px. | Recomputed selected activations during backward instead of storing all of them. |
| Min-SNR gamma 5 | Diffusion timesteps can contribute very uneven gradient magnitudes. | Reweighted timestep losses for more stable, useful learning within only 800 steps. |
| Local SSD cache | Repeated random reads from mounted Google Drive are slow. | The persistent 523 MiB cache was copied from Drive to Colab local storage before training. |
| VAE slicing and tiling | SDXL VAE decoding can create a high inference peak at 1024 px. | Reduced peak inference memory. |
| CPU model offload where needed | Keeping the complete inference pipeline on the T4 can approach the device limit. | Simple LoRA and LoHa comparisons ran safely, with slower inference as the trade-off. |
| Expandable CUDA segments and explicit cleanup | Repeated model loading can fragment the CUDA allocator. | Reduced fragmentation risk between caching, training, and inference phases. |

## Memory and runtime issues

1. **The T4 exposes 14.56 GB, not a full 16.00 GB.** The notebook checks CUDA availability and available device memory before starting.
2. **The main memory win came from phase separation.** Dataset images and VAE latents were prepared before training. Both text encoders were also removed in the first three runs; the hybrid run retained only trainable CLIP-L and removed the VAE and text encoder 2.
3. **The caches are large but intentional.** The first three derived caches are about 523 MiB each, while the hybrid cache is about 386 MiB because it stores CLIP-L input IDs rather than frozen CLIP-L embeddings. They trade disk space for lower repeated compute and training-time VRAM.
4. **LoHa produced the only major logged memory jump.** It remained under the T4 limit, but its conservative peak of 11.0016 GB leaves less safety margin than the other approaches.
5. **The hybrid run increased compute more than memory.** Peak VRAM rose only to 6.3513 GB, but training slowed to about 17.25 s/step because CLIP-L required a live forward and backward pass for every micro-batch.
6. **Inference is slower with CPU offload.** The saved notebook outputs show roughly 27–32 seconds per base 1024 px image. Offloaded fine-tuned inference is slower, especially LoHa. The later LoCon inference-only cell keeps the pipeline on the T4 and uses VAE slicing/tiling.
7. **Warnings are preserved for transparency.** Diffusers prints deprecation warnings for pipeline-level VAE slicing/tiling, and PEFT pipelines print a UNet type warning. The comparison images were still generated successfully.
8. **No completed training log contains an OOM failure.** OOM handling saves the current adapter and full training state before re-raising, so a later Colab session can continue.

## Checkpoint and recovery design

- A checkpoint is written every 50 optimizer steps.
- Adapter weights, 8-bit AdamW state, gradient scaler, global step, CPU RNG, CUDA RNG, and training generator state are saved.
- Files are first written to a temporary checkpoint directory and marked `COMPLETE` only after all required state is present.
- Auto-resume ignores incomplete directories and selects the newest valid checkpoint.
- Only the latest three checkpoints are retained to control Drive usage.
- The notebooks retain only the latest three checkpoints during Colab training. The submission package keeps the smaller final adapter weights and logs required for inference and assessment.

This design was important for free Colab because a disconnect, five-hour runtime limit, or OOM should cost at most the work since the previous 50-step checkpoint.

## Evaluation protocol

The original and fine-tuned pipelines use the exact same ten prompts, seeds, 1024 × 1024 resolution, 30 inference steps, and guidance scale 7.0. This makes each left/right comparison controlled: the adapter is the main changed variable.

The prompts cover:

- a known Naruto character;
- a real person;
- generic male and female characters;
- action and weather;
- a city and village;
- a vehicle and animal;
- an out-of-domain astronaut scene.

Evaluation is qualitative. I judged:

- Naruto-like line work, cel shading, palette, faces, clothing, and environments;
- prompt and subject preservation;
- consistency across character and non-character prompts;
- unwanted identity leakage or Naruto symbols added to generic subjects.

Training loss alone was not used to select the winner: all four final losses are close to 0.06, but their visual behavior is clearly different.

## Run in Google Colab

1. Open the notebook for the approach you want to reproduce.
2. Select **Runtime → Change runtime type → T4 GPU**.
3. Run the notebook cell and authorize Google Drive mounting.
4. Optionally add `HF_TOKEN` to Colab Secrets. The public model and dataset can also be downloaded without authentication, subject to Hugging Face access rules.
5. Keep the existing `/content/drive/MyDrive/sdxl_naruto_*` paths or change the experiment root in the configuration section.
6. If the runtime disconnects, rerun the same cell. The persistent cache and newest complete checkpoint are discovered automatically.

The final comparison stage generates base SDXL images first, releases that pipeline, loads the adapter on the same base model, and generates the same prompts with the same seeds.

## Large-file note

The four cache files are reproducible training artifacts and are not required for inference. They can be excluded from a public GitHub repository and rebuilt by the notebooks. The final adapter weights are the important inference deliverables; use Git LFS or an external model host if the repository host rejects large binary files.

## Limitations and next experiment

- The comparison is qualitative; no CLIP-style similarity or human preference study was run.
- The 1,221-image dataset contains Naruto characters as well as the visual style, so style and identity are not perfectly separated.
- Simple LoRA's strong result sometimes becomes character memorization rather than pure style transfer.
- The hybrid run increases this risk because adapting CLIP-L changes how prompt concepts are represented, not only how the U-Net renders them.
- A useful next experiment would compare LoCon checkpoints 500, 600, 700, and 800 plus lower adapter strengths to retain its visual quality while reducing training time and possible identity leakage.
