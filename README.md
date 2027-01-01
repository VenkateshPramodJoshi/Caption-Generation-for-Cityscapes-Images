# Image Captioning with Mask2Former, CLIP, and GPT-2
 
project_code_final.ipynb builds an image captioner that combines whole-image features with features from selected image regions. It trains on MS COCO 2017 captions, evaluates against human captions on COCO validation images, and tests how the same checkpoint captions urban scenes from Cityscapes.
 
## How the model works
 
1. **Mask2Former** (`facebook/mask2former-swin-base-coco-panoptic`) produces panoptic segments. The notebook ranks them by confidence and uses bounding-box crops from five segments.
2. **CLIP** (`openai/clip-vit-base-patch32`) encodes the full image and each crop. Each 512-dimensional embedding is L2-normalized and concatenated with four normalized bounding-box coordinates. Zero padding fills unused region slots, giving one `[6, 516]` feature tensor per image by default.
3. **The visual projector** maps each feature vector into GPT-2's 768-dimensional embedding space. These vectors form a visual prefix for **GPT-2** (`gpt2`), which generates the caption using beam search.
 
Mask2Former and CLIP stay frozen. The notebook caches COCO training features once, then trains the projector and fine-tunes GPT-2 from those cached tensors and human captions. Caption generation on new images runs feature extraction again.
 
## Setup
 
Use a Jupyter environment with Python, PyTorch, and torchvision. The notebook uses Python 3.12.3. A CUDA-capable GPU is recommended for the full run. The notebook selects CPU when CUDA is unavailable.
 
```bash
python -m pip install jupyterlab torch torchvision transformers datasets requests pillow matplotlib pandas seaborn numpy os pathlib tqdm evaluate nltk pycocoevalcap jupyter lab
```
 
- Install Java and make `java` available on your PATH for the Penn Treebank tokenizer used by the CIDEr cell.
- Allow network access for Hugging Face datasets and model weights, COCO image URLs, and the NLTK resources downloaded by the evaluation cells.
- Open the notebook from the project directory so its relative paths resolve. For the COCO preview and CLIPScore cells, place the COCO validation images under `coco/val2017/` or update `coco_root`. The caption generation cell fetches images directly from COCO URLs.
 
## Run the notebook for each Stage
 
1. Cache COCO features: Run the imports, `Captioner` definition, and streaming cache cells. The notebook attempts the first 70,000 training samples from `phiyodr/coco2017` and skips files already cached. Each file holds a float16 feature tensor and the image's reference captions. Run with CUDA, it will take 7+ hours.
 
2. Train and save: Run `CachedFeaturesDataset`, the training loop, and the checkpoint save cell. The loader samples one reference caption per image on each visit. The loop uses AdamW with a learning rate of `5e-5`, a batch size of 16, and five epochs. Run with CUDA, it will take 3+ hours.
 
3. Load for inference: Run the imports and class definition, then the checkpoint-loading cell. With a compatible checkpoint at `model/captioner_model.pt`, you can skip caching and training.
 
4. Evaluate on COCO: Load the validation split, generate captions for 5,000 images, and run the export and metric cells. BLEU, METEOR, and CIDEr use the generated captions and human references held in memory. The CLIPScore cell loads a separate LAION CLIP model and evaluates the first five image–caption pairs.
 
5. Evaluate on Cityscapes: Use the validation split of `tanganke/cityscapes` to generate captions for 500 images. Save the images and CSV, then run the cell that reads `captions_mapping.csv` and prints caption counts **before** the gallery cell so `captions_df` is defined. The final scoring cell reuses the LAION CLIP model and processor initialized in the COCO section.
 
For a smaller trial, lower `num_samples_to_cache`, `epochs`, the COCO validation loop count, and `num_images_to_test`. Use a fresh cache directory to bound the training set, since the loader reads every `.pt` file in the configured directory. The Cityscapes gallery selects rows 0, 10, 20, and 30, so adjust those indices if you generate fewer than 31 captions.
 
## Outputs
 
| Path | Contents |
| --- | --- |
| `cache/coco_train2017_streamed_features/` | One `.pt` file per cached COCO image, with visual features and reference captions |
| `model/captioner_model.pt` | Full `Captioner` state dictionary |
| `coco_val2017_caption_results/coco_captions_mapping.csv` | Generated COCO captions and reference captions in validation order |
| `caption_results/images/` | Cityscapes validation images saved as PNGs |
| `caption_results/captions_mapping.csv` | Cityscapes image filenames and generated captions |
 
## Results recorded in the notebook
 
The saved run cached 70,000 COCO training samples with valid captions. The average training loss fell from **2.4649** to **2.0222** over five epochs.
 
| Dataset | Metric | Images scored | Value |
| --- | --- | ---: | ---: |
| COCO validation | BLEU | 5,000 | 0.1186 |
| COCO validation | METEOR | 5,000 | 0.3423 |
| COCO validation | CIDEr | 5,000 | 1.0253 |
| COCO validation | Mean CLIPScore | 5,000 | 28.301 |
| Cityscapes validation | Mean CLIPScore | 500 | 25.829 |
 
The Cityscapes split used here has no reference captions, so the notebook uses CLIPScore and caption frequency to inspect transfer to street scenes. It produced **106 unique captions** across 500 images. The most frequent caption, “A car is stopped at a traffic light,” appeared 58 times. The CLIPScore averages cover different sample sizes, so interpret each with its evaluation scope in mind.
