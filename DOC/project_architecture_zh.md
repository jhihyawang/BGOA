# 專案架構與四種策略說明

本文件整理 `NYCU_DL_Final_Project` 的整體架構、四種 bbox-guided object addition 策略、訓練時使用的 loss / trainable module / frozen module，以及評估驗證指標的計算方式。

專案任務是：給定一張原圖 `source image`、一段文字編輯指令 `instruction`，以及使用者指定的 bounding box，模型要在指定區域新增物件，同時盡量保留 bbox 外的背景。

核心 base model 是：

```text
paint-by-inpaint/add-base
```

這是一個基於 `StableDiffusionInstructPix2PixPipeline` 的物件新增模型。原始模型可以根據文字做 image editing，但不一定能控制新增物件的位置，因此本專案設計四種 bbox conditioning 策略：

| 策略 | 主要概念 | 訓練參數 |
| --- | --- | --- |
| Strategy A | 將 bbox mask 直接接到 U-Net input channel | U-Net LoRA + 擴充後的 `conv_in` |
| Strategy B | 不改架構，用 bbox-weighted loss 與 inference-time constraint 控制位置 | U-Net LoRA |
| Strategy C | 用 ControlNet-style branch 在 feature level 注入 bbox 條件 | ControlNet branch |
| Strategy C+ | Strategy C 的二通道版本，分開表示 inner object bbox 與 outer edit region | ControlNet branch |

---

## 1. 四種策略詳細架構

### 1.1 共用基礎：InstructPix2Pix / Paint-by-Inpaint 形式

四種策略都建立在 `paint-by-inpaint/add-base` 上。模型推論時主要有三種條件：

```text
1. noisy target latent：擴散過程中的待去噪 latent
2. source image latent：原圖經 VAE encode 後的 latent，作為 image condition
3. text prompt embedding：文字 instruction 經 text encoder 後的 embedding
```

原始 InstructPix2Pix 類型 U-Net 的 input 通常是：

```text
[noisy target latent, source image latent]
```

在 latent 空間中，`noisy target latent` 是 4 channels，`source image latent` 也是 4 channels，所以原始 U-Net input channel 是 8。

本專案的差異在於：如何把 bbox condition 加進去。

---

### 1.2 Strategy A：Input-Level BBox Conditioning

相關檔案：

```text
framework/sourcecode/model/modelA.py
framework/sourcecode/train.py
framework/sourcecode/infer_strategy_a.py
```

Strategy A 是最直接的做法：把 bbox mask downsample 到 latent resolution，直接串接到 U-Net input。

原始 input：

```text
[noisy_latents, source_latents]
4 + 4 = 8 channels
```

Strategy A input：

```text
[noisy_latents, source_latents, bbox_latent]
4 + 4 + 1 = 9 channels
```

因此 Strategy A 會修改 U-Net 第一層 convolution：

```python
expand_unet_conv_in(pipe.unet, new_in_channels=9)
```

修改方式：

1. 建立新的 `conv_in`，input channel 從 8 改成 9。
2. 前 8 個 channel 複製 pretrained 權重。
3. 新增的 bbox channel 權重初始化為 0。
4. 將 `unet.config.in_channels` 更新為 9。

訓練時：

```text
target image -> VAE encode -> target_latents
target_latents + noise -> noisy_latents
source image -> VAE encode -> source_latents
bbox_mask -> nearest downsample -> bbox_latent

model_input = concat(noisy_latents, source_latents, bbox_latent)
noise_pred = U-Net(model_input, timestep, text_embedding)
loss = weighted MSE(noise_pred, noise)
```

推論時，Strategy A 自己手寫 denoising loop。每一步會做 classifier-free guidance，並把 bbox latent 一起餵入 U-Net：

```text
model_input = concat(latent_model_input, source_latents, bbox_latent)
```

優點：

```text
優點是 bbox 訊號從 U-Net 第一層就進入模型，設計直觀。
```

缺點：

```text
缺點是改動 pretrained U-Net input distribution，訓練比較不穩。
checkpoint 也需要同時保存 LoRA 與修改後的 conv_in 權重。
```

Strategy A checkpoint 會分成兩部分：

```text
strategy_a_<tag>_conv_in.pt
strategy_a_<tag>_lora/
```

---

### 1.3 Strategy B：BBox-Weighted Loss + Inference-Time Constraint

相關檔案：

```text
framework/sourcecode/model/modelB.py
framework/sourcecode/train_strategy_b.py
framework/sourcecode/infer_strategy_b.py
```

Strategy B 不修改 U-Net input channel，也不額外加入 ControlNet。它維持原本 8-channel input：

```text
[noisy_latents, source_latents]
```

訓練時只訓練 U-Net attention layers 上的 LoRA。bbox 主要透過 loss 權重進入訓練：

```text
bbox 內 loss 權重大
bbox 外 loss 權重小
```

所以 Strategy B 的模型本身沒有明確的 bbox feature input；它是靠訓練時「在 bbox 區域犯錯更貴」來鼓勵模型把編輯集中在 bbox 附近。

推論時 Strategy B 額外做兩種限制：

1. latent-space blending
2. pixel-space compositing

latent-space blending 的概念是：每個 denoising step 後，bbox 外的 latent 盡量拉回 source image 的 noisy latent。

程式概念：

```python
source_noisy_latents = scheduler.add_noise(clean_source_latents, initial_noise, timestep)
keep_source = 1.0 - latent_mask
blended_latents = latent_mask * latents + keep_source * source_noisy_latents
latents = latent_blend_strength * blended_latents + (1.0 - latent_blend_strength) * latents
```

更詳細地說，Strategy B 的 denoising loop 同時維護兩條 latent 路徑：

```text
1. 生成路徑 latents：
   這是模型正在逐步 denoise 的 latent，會受到 prompt 與 source image condition 影響。

2. source 參考路徑 source_noisy_latents：
   這是把原圖 source image encode 成 clean_source_latents 後，
   在同一個 timestep 加回同一份 initial_noise 得到的 noisy source latent。
```

為什麼要用 `source_noisy_latents`，而不是直接用 clean source latent？

```text
因為 diffusion denoising 的每個 timestep 都處在不同 noise level。
如果目前 timestep 還很 noisy，生成中的 latents 也應該是 noisy 狀態。
此時若直接把 bbox 外替換成 clean source latent，noise level 會不一致，
反而破壞 scheduler 的 denoising 軌跡。

所以程式會在每個 timestep 用同一份 initial_noise 重新產生
「和目前 timestep noise level 對齊」的 source_noisy_latents。
```

流程可以拆成以下步驟：

```text
Step 0：先準備 source latent

source_img
  -> VAE encode
  -> clean_source_latents
```

```text
Step 1：準備 bbox latent mask

bbox_mask 原本是 image size，例如 512 x 512。
模型 denoising 在 latent resolution，例如 64 x 64。
所以 bbox_mask 會用 nearest interpolation downsample 成 latent_mask。

latent_mask = 1 表示允許生成 / 編輯的區域。
latent_mask = 0 表示希望保留 source 的區域。
```

```text
Step 2：初始化生成 latent

initial_noise = randn_like(clean_source_latents)
latents = initial_noise * scheduler.init_noise_sigma
```

這裡的 `initial_noise` 很重要，後面 source 參考路徑也會使用同一份 noise。這樣才能確保 bbox 外的 source noisy latent 和生成路徑位於一致的 noise trajectory。

```text
Step 3：每個 denoising step 先正常生成

latents
  -> U-Net predicts noise
  -> classifier-free guidance
  -> scheduler.step()
  -> updated latents
```

這一步得到的 `latents` 是模型原本想生成的結果，bbox 內外都可能被改動。

```text
Step 4：建立同 timestep 的 noisy source latent

source_noisy_latents = scheduler.add_noise(
    clean_source_latents,
    initial_noise,
    timestep,
)
```

它代表：

```text
如果 source image 也走到目前這個 timestep，
而且使用同一個 initial_noise，
它在 latent 空間中應該長什麼樣子。
```

```text
Step 5：用 bbox mask 混合兩條路徑

bbox 內：
  使用模型剛生成的 latents。

bbox 外：
  使用 source_noisy_latents，讓背景回到 source image 的 denoising trajectory。
```

公式：

```text
M = latent_mask
Z_gen = latents
Z_src_t = source_noisy_latents

Z_blend = M * Z_gen + (1 - M) * Z_src_t
```

其中：

```text
M = 1 的地方，也就是 bbox 內，保留生成內容。
M = 0 的地方，也就是 bbox 外，換回 source noisy latent。
```

最後還有一個 `latent_blend_strength` 控制 blending 強度：

```text
Z_next = α * Z_blend + (1 - α) * Z_gen
```

其中：

```text
α = latent_blend_strength
```

若：

```text
α = 1.0
```

代表每一步都強制 bbox 外完全貼回 source noisy latent。

若：

```text
α = 0.5
```

代表只做一半強度的拉回，bbox 外仍允許模型保留部分生成改動。

若：

```text
α = 0.0
```

等於關閉 latent-space blending，只保留原本 denoising 結果。

用一個簡化圖表示：

```text
每個 timestep：

              prompt + source condition
                       |
latents_t  --->      U-Net      ---> scheduler.step ---> Z_gen
   |                                                   |
   |                                                   v
   |      clean_source_latents + same initial_noise -> Z_src_t
   |                                                   |
   +-------------------- latent_mask ------------------+
                       |
                       v
          Z_next = M * Z_gen + (1 - M) * Z_src_t
```

這個方法的效果是：

```text
bbox 內：讓模型自由生成新物件。
bbox 外：每一步都把 latent 拉回原圖對應的 noisy latent，降低背景漂移。
```

但它也有副作用：

```text
1. bbox 邊界可能比較硬，因為 bbox 內外 latent 來自不同路徑。
2. 如果 bbox 太小，物件可能沒有足夠空間生成完整形狀。
3. bbox 外雖然保留得好，但模型較難自然生成陰影、反光或接觸面。
4. 這不是模型內部真正理解 bbox，而是推論過程中的硬性約束。
```

pixel-space compositing 則是在最後輸出影像時，把 bbox 外區域直接換回 source image：

```python
Image.composite(generated, source, bbox_mask)
```

換句話說，Strategy B 的背景保留能力很強，因為它有硬性保護 bbox 外區域；但模型對 bbox 的理解不是 intrinsic conditioning，而是靠 loss 與推論限制完成。

優點：

```text
架構侵入性最低，訓練成本低，只需要 LoRA。
bbox 外背景保留效果通常最好。
```

缺點：

```text
模型本身沒有吃 bbox feature，因此空間控制比較像後處理約束。
若 bbox 太小或文字需求複雜，生成物可能被限制得太保守。
```

---

### 1.4 Strategy C：Single-Channel ControlNet-Style BBox Conditioning

相關檔案：

```text
framework/sourcecode/model/modelC.py
framework/sourcecode/train_strategy_c.py
framework/sourcecode/infer_strategy_c.py
```

Strategy C 使用 ControlNet-style 架構。它不修改原本 U-Net input channel，而是建立一個由 U-Net 初始化而來的 ControlNet branch。

主 U-Net 輸入仍是：

```text
[noisy_latents, source_latents]
```

額外的 bbox condition 則進入 ControlNet：

```text
controlnet_cond = bbox_mask
```

ControlNet 會輸出：

```text
down_block_additional_residuals
mid_block_additional_residual
```

這些 residual features 會加到 frozen U-Net 的多層 feature 中：

```python
down_residuals, mid_residual = controlnet(...)

noise_pred = pipe.unet(
    model_input,
    timesteps,
    encoder_hidden_states=encoder_hidden_states,
    down_block_additional_residuals=down_residuals,
    mid_block_additional_residual=mid_residual,
).sample
```

訓練時原始 U-Net 被凍結，只訓練 ControlNet branch。這讓 bbox 條件能在多尺度 feature level 影響 denoising，同時保留 pretrained editing U-Net 的能力。

Strategy C 支援幾種 control condition mode：

```text
object-mask：直接用 object mask 當 condition
bbox：用 object mask 的 tight bbox rectangle 當 condition
inner-outer：Strategy C+ 使用，見下一節
```

在主實驗中，Strategy C 使用：

```text
control-conditioning-mode = bbox
conditioning_channels = 1
```

訓練時還有 bbox shifting augmentation：

```text
以一定機率把 target object crop 從原本位置搬到新位置，
同時更新訓練用的 object mask / bbox condition。
```

這個設計讓模型學到「bbox 位置可以控制物件位置」，而不是只記住資料集中原本的物件位置。

優點：

```text
bbox 條件以 feature-level residual 注入，空間控制比 A/B 更自然。
主 U-Net 凍結，可以降低破壞 pretrained editing 能力的風險。
```

缺點：

```text
single-channel bbox 同時代表 object extent 與 edit region。
當 bbox 被 padding 或放大時，模型可能把它理解成物件也要變大，造成 scale drift。
```

---

### 1.5 Strategy C+：Inner / Outer Two-Channel ControlNet Conditioning

相關檔案同 Strategy C：

```text
framework/sourcecode/train_strategy_c.py
framework/sourcecode/infer_strategy_c.py
```

Strategy C+ 是 Strategy C 的改良版。核心想法是把「物件應該出現的範圍」和「允許模型調整邊界與背景融合的範圍」分開表示。

ControlNet condition 從 1 channel 改成 2 channels：

```text
channel 0: inner bbox
channel 1: outer bbox
```

其中：

```text
inner bbox = object tight bbox
outer bbox = inner bbox 加上 padding，例如 24 pixels
```

程式中由 `prepare_control_condition(..., mode="inner-outer")` 產生：

```python
inner_bbox = make_bbox_mask_batch(object_mask, padding=0)
outer_bbox = make_bbox_mask_batch(object_mask, padding=outer_padding)
controlnet_cond = torch.cat([inner_bbox, outer_bbox], dim=1)
loss_mask = inner_bbox
```

因此 C+ 的 ControlNet 有兩個 conditioning channels：

```python
conditioning_channels = 2
```

推論時也會產生二通道 condition：

```python
bbox_to_inner_outer_mask_tensor(bbox, outer_padding, image_size)
```

設計意義：

```text
inner bbox 告訴模型物件大小與主要位置。
outer bbox 告訴模型可以使用周圍空間做邊界、陰影、接觸面與背景融合。
```

優點：

```text
比 Strategy C 更清楚地分離 object extent 與 edit area。
可降低 single-channel bbox 放大後造成物件跟著變大的問題。
```

缺點：

```text
仍然需要訓練 ControlNet branch。
若訓練資料或 augmentation 不足，outer region 的語意可能仍不穩定。
```

---

## 2. 專案詳細架構：資料、訓練、Loss、Trainable / Frozen Modules

### 2.1 主要目錄架構

```text
NYCU_DL_Final_Project/
├── README.md
├── DOC/
│   ├── experiment_summary.md
│   ├── final_presentation_report_draft.md
│   ├── experiment_run_guide.md
│   └── ...
├── framework/
│   ├── environment.yml
│   └── sourcecode/
│       ├── pipe_bbox_dataset.py
│       ├── train.py
│       ├── train_strategy_b.py
│       ├── train_strategy_c.py
│       ├── infer_strategy_a.py
│       ├── infer_strategy_b.py
│       ├── infer_strategy_c.py
│       ├── evaluate.py
│       ├── interactive_all_strategies_demo.py
│       └── model/
│           ├── modelA.py
│           ├── modelB.py
│           └── modelC.py
├── scripts/
│   ├── run_all_strategies_train_infer.sh
│   ├── run_magicbrush_generalization.sh
│   ├── run_fixed_location_ablation.sh
│   ├── run_bbox_variation_grid_infer.sh
│   └── run_interactive_demo.sh
├── logs/
├── results/
├── checkpoints/
└── data/
```

重要檔案用途：

| 檔案 | 功能 |
| --- | --- |
| `pipe_bbox_dataset.py` | 載入 PIPE / PIPE_Masks / MagicBrush，產生 source、target、object mask、bbox mask |
| `modelA.py` | Strategy A 的 conv_in 擴充、LoRA、freeze 設定 |
| `modelB.py` | Strategy B 的 LoRA pipeline |
| `modelC.py` | Strategy C/C+ 的 ControlNet-style pipeline |
| `train.py` | Strategy A 訓練 |
| `train_strategy_b.py` | Strategy B 訓練 |
| `train_strategy_c.py` | Strategy C 與 C+ 訓練 |
| `infer_strategy_a.py` | Strategy A 推論與 bbox sweep |
| `infer_strategy_b.py` | Strategy B 推論、latent blending、pixel composite |
| `infer_strategy_c.py` | Strategy C/C+ 推論與 bbox sweep |
| `evaluate.py` | 自動評估各種輸出圖片 |
| `interactive_all_strategies_demo.py` | 單張圖片互動式四策略比較 |

---

### 2.2 Dataset 與資料前處理

主要訓練與 in-domain evaluation 使用 PIPE：

```text
paint-by-inpaint/PIPE
paint-by-inpaint/PIPE_Masks
```

PIPE sample 提供：

```text
source_img
target_img
Instruction_VLM-LLM
Instruction_Class
Instruction_Ref_Dataset
img_id
ann_id
```

PIPE_Masks 提供 object mask。專案用 `(img_id, ann_id)` 對應 PIPE 與 PIPE_Masks：

```python
mask_index[(img_id, ann_id)] = idx
```

每筆資料會產生：

```text
source_img：原圖，resize 到 512 x 512
target_img：新增物件後的目標圖，resize 到 512 x 512
object_mask：新增物件的 binary mask
bbox：由 object_mask.getbbox() 得到的 tight bounding box
bbox_mask：把 bbox 填滿成矩形 binary mask
instruction：從三個 instruction 欄位中挑第一個非空字串
```

MagicBrush 用於 cross-dataset generalization：

```text
osunlp/MagicBrush
```

MagicBrush 的 bbox 由 source / target 差異估計：

```text
source_img 與 target_img 做 pixel difference
diff 大於 threshold 的區域視為 edit mask
再由 edit mask 算 bbox
```

---

### 2.3 訓練共同流程

三個訓練程式的 denoising training 大致相同：

```text
1. source_img, target_img, bbox/object mask 讀入 GPU
2. target_img 經 VAE encode 成 target_latents
3. 對 target_latents 加入 Gaussian noise
4. 隨機抽 timestep
5. source_img 經 VAE encode 成 source_latents
6. instruction 經 tokenizer + text_encoder 變成 text embedding
7. strategy-specific conditioning
8. U-Net 預測 noise
9. 用 weighted denoising MSE 訓練
```

target latent encoding：

```python
images = images * 2.0 - 1.0
latents = vae.encode(images).latent_dist.sample()
target_latents = latents * vae.config.scaling_factor
```

source latent encoding：

```python
images = images * 2.0 - 1.0
source_latents = vae.encode(images).latent_dist.mode()
```

訓練目標是預測 diffusion noise：

```text
noise_pred ≈ noise
```

---

### 2.4 Loss Function：BBox-Weighted Denoising MSE

三種訓練程式都使用同一類 loss：

```python
per_pixel_loss = mse_loss(noise_pred, noise, reduction="none")
```

若 `bbox_loss_weight <= 1`：

```text
loss = mean(per_pixel_loss)
```

若 `bbox_loss_weight > 1`，會把 bbox mask downsample 到 latent size，並提高 bbox 內權重：

```python
latent_bbox_mask = interpolate(bbox_mask, size=noise_pred.shape[-2:])
weight = 1.0 + (bbox_loss_weight - 1.0) * latent_bbox_mask
loss = sum(per_pixel_loss * weight) / sum(weight)
```

預設：

```text
bbox_loss_weight = 8.0
```

因此 bbox 內的 denoising error 權重約為 8，bbox 外權重為 1。

公式可以寫成：

```text
L = Σ_i w_i ||ε_pred,i - ε_i||² / Σ_i w_i

w_i = 1 + (λ - 1) M_i
```

其中：

```text
ε_pred：模型預測的 noise
ε：真實加入的 Gaussian noise
M_i：latent-space bbox mask，bbox 內為 1，外部為 0
λ：bbox_loss_weight，預設 8
```

---

### 2.5 Conditioning Dropout

Strategy A/B 使用 conditioning dropout，目的是讓模型學會 classifier-free guidance 所需的條件缺失情況。

預設：

```text
conditioning_dropout_prob = 0.05
```

做法：

```text
一部分樣本把 prompt 變成空字串。
一部分樣本把 source_latents 歸零。
Strategy A 也會同時把 bbox_mask 歸零。
```

Strategy C/C+ 目前訓練程式沒有使用這個 conditioning dropout。

---

### 2.6 各策略 Trainable / Frozen Modules

#### Strategy A

載入位置：

```text
framework/sourcecode/model/modelA.py
```

Frozen：

```text
VAE frozen
Text Encoder frozen
U-Net 原始參數大多 frozen
```

Trainable：

```text
U-Net conv_in
U-Net attention LoRA
```

LoRA target modules：

```python
["to_q", "to_k", "to_v", "to_out.0"]
```

也就是 attention 的 query/key/value/output projection。

Strategy A 特別需要訓練 `conv_in`，因為 input channel 從 8 改成 9，新增的 bbox channel 需要學到有效權重。

#### Strategy B

載入位置：

```text
framework/sourcecode/model/modelB.py
```

Frozen：

```text
VAE frozen
Text Encoder frozen
U-Net 原始參數 frozen
```

Trainable：

```text
U-Net attention LoRA
```

LoRA target modules 同 Strategy A：

```python
["to_q", "to_k", "to_v", "to_out.0"]
```

Strategy B 不修改 U-Net input，不訓練 `conv_in`。

#### Strategy C

載入位置：

```text
framework/sourcecode/model/modelC.py
```

Frozen：

```text
VAE frozen
Text Encoder frozen
主 U-Net frozen
```

Trainable：

```text
ControlNet branch 全部 trainable
```

ControlNet 由主 U-Net 初始化：

```python
ControlNetModel.from_unet(
    unet,
    conditioning_channels=1,
    load_weights_from_unet=True,
)
```

#### Strategy C+

Frozen / trainable 與 Strategy C 相同。

差異是 ControlNet conditioning channels：

```text
Strategy C:  conditioning_channels = 1
Strategy C+: conditioning_channels = 2
```

C+ 的二通道 ControlNet 仍然由 U-Net 初始化，只是 conditioning input layer 對應到 2-channel condition。

---

### 2.7 Strategy C/C+ 的 BBox Shifting Augmentation

`train_strategy_c.py` 中有一個重要設計：`make_shifted_bbox_batch()`。

它會以 `bbox_shift_prob` 的機率，把 target image 中的 object crop 搬到另一個位置，並同步更新 mask。

預設主實驗：

```text
bbox_shift_prob = 0.5
bbox_placement = random
```

固定位置 ablation：

```text
bbox_shift_prob = 1.0
bbox_placement = top-left
```

搬移方式：

```text
1. 從 object_mask 算出 object bbox
2. 裁切 target_img 中 object bbox 區域
3. 建立 pseudo_target = source_img copy
4. 把裁切出的 object 按照 mask 貼到新 bbox 位置
5. 產生新的 pseudo_mask
6. 用 pseudo_target 和 pseudo_mask 進行訓練
```

這個 augmentation 是為了測試與強化 bbox controllability。

---

### 2.8 Checkpoint 格式

Strategy A：

```text
strategy_a_<tag>_conv_in.pt
strategy_a_<tag>_lora/
```

Strategy B：

```text
strategy_b_<tag>_lora/
```

Strategy C：

```text
strategy_c_<tag>_controlnet/
```

Strategy C+：

```text
strategy_c_<tag>_controlnet/
```

C+ 雖然資料夾 prefix 仍是 `strategy_c_`，但它放在 `strategy_cplus/` checkpoint directory 下，而且 ControlNet 是 2-channel condition 版本。

常用 final tag：

```text
final_epoch_0010_step_002560
```

---

## 3. 各種評估驗證的計算方式

評估程式：

```text
framework/sourcecode/evaluate.py
```

主要輸入是各策略 inference 後輸出的：

```text
*_source.png
*_target.png
*_strategy_a.png
*_bbox_<name>_strategy_b.png
*_bbox_<name>_strategy_c.png
*_info.txt
```

`*_info.txt` 內記錄：

```text
prompt
bbox_xyxy
index
split
seed
guidance_scale
image_guidance_scale
...
```

評估會逐張 output 計算 per-image metrics，然後依照：

```text
(strategy_dir, bbox_name)
```

做平均 summary。

---

### 3.1 Inside-BBox Output-Target L1 / MSE

目的：衡量 bbox 內生成內容與 ground-truth target 是否接近。

先建立 bbox mask：

```text
inner_mask = pixels inside requested bbox
```

L1：

```text
inside_output_target_l1
= mean_{pixels in bbox}( mean_rgb(|output - target|) )
```

MSE：

```text
inside_output_target_mse
= mean_{pixels in bbox}( mean_rgb((output - target)^2) )
```

解讀：

```text
越低越好。
代表 bbox 內新增物件越接近資料集 target。
```

限制：

```text
target image 只是資料集中的其中一種合理答案。
生成一個不同但合理的物件時，這個分數可能仍然不好。
```

---

### 3.2 Outside-BBox Output-Source L1 / MSE

目的：衡量 bbox 外背景是否保留 source image。

mask：

```text
outside_mask = not inner_mask
```

L1：

```text
outside_output_source_l1
= mean_{pixels outside bbox}( mean_rgb(|output - source|) )
```

MSE：

```text
outside_output_source_mse
= mean_{pixels outside bbox}( mean_rgb((output - source)^2) )
```

解讀：

```text
越低越好。
代表 bbox 外越接近原圖，背景保留越好。
```

Strategy B 通常這項很強，因為它推論最後會做 pixel composite，把 bbox 外換回 source。

---

### 3.3 Outside-Outer Output-Source L1 / MSE

有些策略允許 bbox 外一圈 padding 作為 edit blending region，因此 evaluator 也計算 outer bbox 外的背景保留。

outer bbox：

```text
outer_bbox = bbox + outer_padding
```

預設：

```text
outer_padding = 24
```

mask：

```text
outside_outer_mask = not outer_bbox_mask
```

metrics：

```text
outside_outer_output_source_l1
outside_outer_output_source_mse
```

解讀：

```text
越低越好。
比 outside-bbox 指標更寬容，因為它允許 bbox 周圍一圈被改動。
```

---

### 3.4 Whole-Image L1

程式也計算整張圖的 L1：

```text
whole_output_source_l1
whole_output_target_l1
```

定義：

```text
whole_output_source_l1 = mean_all_pixels(mean_rgb(|output - source|))
whole_output_target_l1 = mean_all_pixels(mean_rgb(|output - target|))
```

用途：

```text
whole_output_source_l1 可以看整體改動量。
whole_output_target_l1 可以看整體接近 target 的程度。
```

---

### 3.5 Changed-Region Proxy

因為生成圖沒有真正的 segmentation mask，所以 evaluator 用 output 與 source 的 pixel difference 估計「模型實際改動的區域」。

計算方式：

```python
diff = mean_rgb(abs(output - source))
changed = diff > threshold
```

預設：

```text
change_threshold = 0.08
```

也就是 RGB normalized 到 0 到 1 後，平均差異大於 0.08 的 pixel 被視為 changed pixel。

---

### 3.6 Changed-Region IoU with BBox

目的：衡量模型實際改動區域與 requested bbox 的重疊程度。

```text
changed_bbox_iou
= area(changed ∩ bbox) / area(changed ∪ bbox)
```

解讀：

```text
越高越好。
代表模型的改動區域越符合指定 bbox。
```

注意：

```text
如果生成物比 bbox 小很多，IoU 可能不高。
如果模型剛好只改 bbox 內一小塊，inside ratio 可能高，但 IoU 不一定高。
```

---

### 3.7 Changed Inside BBox Ratio

目的：衡量所有 changed pixels 中，有多少比例落在 bbox 內。

```text
changed_inside_bbox_ratio
= area(changed ∩ bbox) / area(changed)
```

解讀：

```text
越高越好。
代表模型的改動越集中在 bbox 內。
```

Strategy B 通常此項很高，因為 bbox 外會被 latent blending / pixel composite 壓住。

---

### 3.8 BBox Coverage by Change

目的：衡量 bbox 區域有多少比例真的被模型改動。

```text
bbox_coverage_by_change
= area(changed ∩ bbox) / area(bbox)
```

解讀：

```text
越高代表 bbox 內被改動得越多。
但不一定越高越好，因為有些物件不需要填滿整個 bbox。
```

它比較適合作為輔助指標，用來看模型是否完全忽略 bbox。

---

### 3.9 Changed Center Distance to BBox Center

目的：衡量實際改動區域中心是否靠近 requested bbox 中心。

changed center：

```text
changed_center_x = mean x-coordinate of changed pixels
changed_center_y = mean y-coordinate of changed pixels
```

bbox center：

```text
bbox_center_x = (x1 + x2) / 2
bbox_center_y = (y1 + y2) / 2
```

pixel distance：

```text
changed_to_bbox_center_distance_px
= sqrt((changed_center_x - bbox_center_x)^2 + (changed_center_y - bbox_center_y)^2)
```

normalized distance：

```text
changed_to_bbox_center_distance_norm
= distance_px / sqrt(width^2 + height^2)
```

解讀：

```text
越低越好。
代表模型實際修改區域的中心越接近指定 bbox 中心。
```

---

### 3.10 CLIP Text-Image Similarity

若執行 `evaluate.py` 時加上：

```bash
--enable-clip
```

會載入：

```text
openai/clip-vit-base-patch32
```

並計算：

```text
clip_output_prompt_similarity
clip_target_prompt_similarity
```

計算方式：

```text
image_features = CLIP image encoder(output)
text_features = CLIP text encoder(prompt)
normalize image_features and text_features
similarity = cosine similarity
```

解讀：

```text
越高越好。
代表輸出影像與文字 instruction 的語意越接近。
```

限制：

```text
CLIP 不一定精準判斷物件是否在 bbox 內。
所以它主要評估 text alignment，不是 spatial alignment。
```

---

### 3.11 LPIPS Perceptual Distance

若執行 `evaluate.py` 時加上：

```bash
--enable-lpips
```

會計算 perceptual distance：

```text
lpips_output_target_whole
lpips_output_source_whole
lpips_output_target_inside_bbox
lpips_output_source_inside_bbox
```

預設 backbone：

```text
alex
```

如果無法下載 pretrained backbone，可使用：

```bash
--lpips-random-backbone
```

但 random backbone 只適合作為離線 fallback，不是標準 LPIPS。

解讀：

```text
越低越好。
LPIPS 比 pixel L1/MSE 更接近感知差異。
```

inside bbox LPIPS 會先 crop bbox。如果 crop 太小，會 resize 到至少：

```text
lpips_min_crop_size = 64
```

---

### 3.12 PIPE In-Domain Evaluation

主實驗在 PIPE test split 上評估。典型流程：

```bash
RUN_TRAIN=0 INDICES=all MAX_EVAL_SAMPLES=0 \
conda run -n DL_Final bash scripts/run_all_strategies_train_infer.sh
```

產生四個 strategy output directory：

```text
results/all_strategies_matched/strategy_a
results/all_strategies_matched/strategy_b
results/all_strategies_matched/strategy_c
results/all_strategies_matched/strategy_cplus
```

再用 evaluator：

```bash
python framework/sourcecode/evaluate.py \
  --results-root results/all_strategies_matched \
  --output-csv results/evaluation/all_strategies_full_per_image_all_metrics.csv \
  --summary-csv results/evaluation/all_strategies_full_summary_all_metrics.csv \
  --enable-clip \
  --enable-lpips
```

PIPE evaluation 主要看：

```text
1. bbox 內是否接近 target
2. bbox 外是否保留 source
3. changed region 是否落在 bbox
4. prompt 語意是否符合
5. perceptual distance 是否合理
```

---

### 3.13 MagicBrush Cross-Dataset Generalization

MagicBrush 用來測試模型是否能泛化到不同資料集。

流程：

```bash
INDICES=all MAX_SAMPLES=0 NO_BASELINE=1 \
conda run -n DL_Final bash scripts/run_magicbrush_generalization.sh
```

重點：

```text
模型仍然使用 PIPE 訓練好的 checkpoint。
不對 MagicBrush 做 fine-tuning。
```

MagicBrush bbox 由 source-target difference 估計，因此 evaluator 也支援：

```bash
--bbox-source source-target-diff
```

這可以避免舊 metadata bbox 不準時影響評估。

---

### 3.14 Fixed-Location Ablation

固定位置 ablation 用來測試模型是否真的學會 bbox spatial control，而不是只記住 training distribution。

訓練設定：

```text
bbox_shift_prob = 1.0
bbox_placement = top-left
```

也就是所有 training pseudo-target object 都被搬到左上角。

推論時使用 bbox sweep：

```text
zero
top_left
center
bottom_right
original
```

若模型在只看過 top-left 訓練的情況下，推論時仍能跟著 center / bottom-right bbox 產生物件，代表 bbox condition 具有可轉移的 spatial signal。

腳本：

```bash
MODE=both \
conda run -n DL_Final bash scripts/run_fixed_location_ablation.sh
```

---

### 3.15 BBox Sweep / Spatial Controllability Visualization

BBox sweep 是質化評估空間可控性的主要方式。

支援 sweep modes：

```text
corners：同樣 bbox 大小，移到四角與中心
small-corners：先把 bbox 縮小，再移到四角與中心
vertical：同樣 bbox 大小，上 / 中 / 下移動
ablation：zero / top-left / center / bottom-right / original
```

目的：

```text
觀察同一張 source image、同一個 prompt、同一個 seed 下，
只改 bbox 位置時，生成物是否跟著移動。
```

腳本：

```bash
SWEEP_MODES="corners small-corners" \
conda run -n DL_Final bash scripts/run_bbox_variation_grid_infer.sh
```

---

## 4. 四策略比較重點整理

| 面向 | Strategy A | Strategy B | Strategy C | Strategy C+ |
| --- | --- | --- | --- | --- |
| bbox 進入位置 | U-Net input channel | loss + inference constraint | ControlNet feature residual | ControlNet feature residual |
| 是否修改 U-Net input | 是，8 -> 9 channels | 否 | 否 | 否 |
| trainable | conv_in + LoRA | LoRA | ControlNet | ControlNet |
| frozen | VAE、Text Encoder、大部分 U-Net | VAE、Text Encoder、原 U-Net | VAE、Text Encoder、主 U-Net | VAE、Text Encoder、主 U-Net |
| bbox 控制型態 | 直接 input conditioning | 間接約束 | feature-level conditioning | inner/outer feature-level conditioning |
| 背景保留 | 中等 | 最強，因為有 composite | 中等 | 中等偏好 |
| 空間控制 | 直觀但訓練較不穩 | 較偏後處理 | 較自然 | 較自然且能分離物件區與融合區 |
| 主要問題 | 改 pretrained input distribution | 不是真正 intrinsic bbox condition | bbox 尺寸與 edit region 糾纏 | 架構較複雜，仍需足夠訓練 |

---

## 5. 一句話總結

本專案的四種方法可以看成從「最直接」到「最結構化」的 bbox conditioning 演進：

```text
Strategy A：把 bbox 直接塞進 U-Net input。
Strategy B：不改模型，用 loss 與推論限制把改動壓在 bbox。
Strategy C：用 ControlNet 在 feature level 告訴 frozen U-Net bbox 在哪裡。
Strategy C+：把 bbox 拆成 inner object region 與 outer edit region，讓模型同時知道物件位置與可融合範圍。
```

評估上，專案同時看三件事：

```text
1. 物件是否符合 target / prompt。
2. 改動是否集中在指定 bbox。
3. bbox 外背景是否保留 source。
```

因此單一 metric 無法完整代表結果，需要搭配 inside/outside pixel metrics、changed-region spatial metrics、CLIP、LPIPS，以及 bbox sweep 視覺化一起判斷。
