# DermaScope | From dermoscopic image to explained report

**PowerPoint outline · 12 slides · approximately 10 minutes, including a live demo**  
Project snapshot checked on 4 December 2026.

### 1. DermaScope

**On the slide**

- A local research application for exploring seven classes of skin lesions.
- Users scan one dermoscopic image, compare model scores, and save a report.
- A disease atlas and a local chat guide help users interpret what they see.

**Speaker note.** Open with the question that motivates the project. “If a classifier gives one lesion a score of 80%, what does that number tell the person looking at it?” Return to that question when demonstrating the report.

**Visual.** Use the scanner landing page with the sample-image button visible.

### 2. What happens during a scan?

**On the slide**

1. Choose a dermoscopic JPG or PNG up to 10 MB, drop it onto the scanner, or load the built-in sample.
2. Select **Analyze image**. The API decodes and preprocesses the image, then runs the classifier.
3. Review the selected label, all seven scores, their interpretation, and suggested next steps.
4. Open an atlas entry, ask Scan guide about a score, or revisit the report in History.

**Speaker note.** A dermoscopic image is a close-up acquired with a dermatoscope. Describe the intended input clearly. Performance on ordinary phone photographs has not been established here.

### 3. What can the model classify?

| Code | Model label | What the audience should know |
| --- | --- | --- |
| NV | Melanocytic nevi | The dataset category for common moles. |
| MEL | Melanoma | Tracked separately in evaluation because missed melanoma cases matter. |
| BCC | Basal cell carcinoma | A distinct skin cancer class. |
| BKL | Benign keratosis-like lesions | Groups several conditions, including seborrheic keratoses and solar lentigines. |
| AKIEC | Actinic keratoses and intraepithelial carcinoma | Groups actinic keratosis and carcinoma in situ under one output. |
| DF | Dermatofibroma | A category of fibrous skin growths. |
| VASC | Vascular lesions | A group of blood vessel lesions that includes angiomas. |

**Speaker note.** Use AKIEC to explain the limits of a label. Even a strong score for this group cannot tell the viewer which of its individual conditions is present. The atlas uses the same seven codes as the report. [Atlas entries and condition-specific references](frontend/src/atlas-data.json)

### 4. Where do the images come from?

| Current manifest | HAM10000 images | Additional evaluation images | Total |
| --- | ---: | ---: | ---: |
| Training | 7,009 | 0 | 7,009 |
| Validation | 2,004 | 382 | 2,386 |
| Test | 1,002 | 383 | 1,385 |
| **Total** | **10,015** | **765** | **10,780** |

**Speaker note.** These counts come from the prepared CSV files. The pipeline groups HAM10000 records by lesion ID so multiple views of one lesion stay together. It also removes external records with image IDs already present in HAM10000. Renamed duplicates would require a separate check. Both validation and test contain a mixture of sources. [Prepared manifests](data/splits) · [Split implementation](pipelines/preprocessing/build_splits.py)

**Visual.** Use three stacked bars with consistent colors for HAM10000 and the additional evaluation set. Label the bars with record counts.

### 5. How an image becomes seven scores

**On the slide**

1. **Prepare the image.** Decode to RGB, apply the configured color correction, resize to 260 × 260 pixels, and normalize the channels.
2. **Extract features.** A torchvision EfficientNet-B2 backbone turns the image into a feature vector.
3. **Combine available information.** The configured model can combine image features with encoded age, sex, and lesion location.
4. **Score the labels.** The classifier produces seven outputs. Softmax converts them into relative scores that sum to one before rounding.

**Speaker note.** The scan form sends the image only. The API also accepts optional metadata, and the encoder handles missing values. Training uses random crops, flips, rotation, and color variation. Inference uses deterministic transforms so the uploaded image follows a consistent processing path. [Model](pipelines/training/model.py) · [Transforms](pipelines/preprocessing/transforms.py) · [Inference service](backend/services/inference_service.py)

### 6. Why class imbalance shapes training

**On the slide**

- The training set includes **4,692 nevi** and **81 dermatofibromas**. Overall accuracy can hide poor performance on less common classes.
- The initial training configuration uses pretrained weights, AdamW, focal loss, and up to 20 epochs with early stopping.
- Fine-tuning is configured for up to 12 more epochs with logit-adjusted loss and separate learning rates for the backbone and classifier head.
- An optional validation stage searches for class multipliers with a melanoma recall target of 0.85.

**Speaker note.** Recall answers “Of the labeled melanoma images, how many did the model identify?” The 0.85 figure is a tuning objective. A performance claim requires the measured result on held-out test images. [Training configuration](configs/train_config.yaml) · [Threshold tuning](pipelines/training/threshold_tuning.py)

### 7. How the application fits together

| Component | Responsibility |
| --- | --- |
| React, TypeScript, and Vite | Image selection, confidence chart, history, atlas, and chat interface |
| Flask API | Validates uploads, serves predictions, reports model health, and sends guide requests to local Ollama |
| PyTorch and torchvision | Load the checkpoint and run EfficientNet-B2 inference |
| Browser IndexedDB | Stores report data, including the filename, scores, and timestamp |
| Ollama and Qwen2.5-Coder 7B | Generate a text explanation using the current screen and supplied reference material |

**Suggested diagram**

```text
Browser ── image ─────► Flask ──► EfficientNet-B2 ──► seven scores
   │                                                   │
   ├── Scan report ◄───────────────────────────────────┘
   ├── Save / reopen ──► IndexedDB
   └── Guide question ─► Flask + atlas + report context ─► local Qwen
```

**Speaker note.** Point to the two model paths. EfficientNet processes the image and produces the scores. Qwen receives text and explains the existing report. [Flask app](backend/app.py) · [Local guide route](backend/routes/guide.py)

### 8. How to read the confidence map

**On the slide**

- Each bar shows one class’s share of the model’s output. The chart compares labels for the whole image.
- A hypothetical **70% versus 25%** gives a **45 percentage-point gap** between those two labels.
- Close scores show that labels compete. Even a large gap cannot establish a diagnosis or a calibrated probability of disease.
- When tuned class multipliers are active, they can change the selected label. The bars continue to display raw scores.

**Speaker note.** Point to two bars in the live report and read their actual values. Explain that the chart answers “How did this model distribute its confidence?” It cannot identify which pixels influenced the prediction. [Report rendering](frontend/src/components/PredictionResult.tsx)

### 9. What users can do after a prediction

**On the slide**

- **Review next steps.** Each report describes the score gap and provides guidance on seeking a clinician’s assessment.
- **Inspect a condition.** Each atlas entry includes a reference image, features someone might notice, precautions, and steps after a clinician confirms the diagnosis.
- **Return to the report.** History reopens reports from the same browser and offers a text download with all seven scores, guidance, and sources.

**Speaker note.** Open the atlas entry from a score bar. Show the separate heading for care after a confirmed diagnosis so the audience understands when those steps apply. Uploaded images are excluded from browser history. [Report storage and export](frontend/src/reports.ts) · [Disease atlas](frontend/src/atlas-data.json)

### 10. How Scan guide knows what the user means

**On the slide**

- Flask sends questions to the locally installed `qwen2.5-coder:7b` model through Ollama.
- Context includes the current page, the seven atlas entries, and up to four earlier exchanges.
- An open report adds the selected label, seven scores, threshold status, and displayed next steps. An open atlas entry identifies the condition being read.
- The guide receives text. Images and unrelated history records stay outside its request.

**Speaker note.** Ask “What score did the selected label receive?” and then “Does that number tell me my chance of having it?” These two questions demonstrate both access to the report and continuity across chat turns. The guide is instructed to use the supplied material and acknowledge missing information. Generated answers can still be wrong. [Guide implementation](backend/routes/guide.py)

### 11. What has been demonstrated, and what remains to measure?

| Evidence | Interpretation |
| --- | --- |
| A live sample upload returned seven scores from a local checkpoint. | The scan and inference path works for that sample. |
| Verification exercised history persistence, downloads, atlas navigation, and chat context. | The main report workflow is implemented. |
| A live Qwen test repeated a report’s displayed score and answered a follow-up about its meaning. | The guide can use supplied report context. |
| The evaluator computes accuracy, balanced accuracy, macro F1, macro precision, per-class recall, melanoma recall, and a confusion matrix. | The project has a way to measure classifier performance. |

**Speaker note.** At the snapshot date, both `stage1_best.pth` and `best_model.pth` were present. The demonstrated local scanner used the stage-one checkpoint. No saved test evaluation or tuned-threshold JSON was present in the checkpoint directory at inspection. Leave test accuracy and achieved melanoma recall unreported until the intended checkpoint is evaluated. [Evaluator](pipelines/training/evaluate.py)

### 12. Live demo and closing

**Demo sequence**

1. Open **Scanner → Try a sample → Analyze image**.
2. Read the top two scores and explain their gap.
3. Ask **Scan guide** what the selected score means.
4. Open the corresponding **Disease atlas** entry and show its precautions.
5. Open **History**, revisit the same report, and download it.

**Closing line.** “DermaScope makes a model’s output inspectable. You can see every score, ask what it means, and keep the report for a conversation with a clinician.”

**Proposed next work.** Evaluate a fixed checkpoint, report results separately for HAM10000 and the additional evaluation images, and assess calibration before interpreting scores as individual risk. These are proposed analyses.

## Presenter reference

- **Local demo.** From the repository root, build the frontend with `npm --prefix frontend run build` and start the combined app with `python -m scripts.run_local` in the configured Python environment. The local URL is [DermaScope](http://127.0.0.1:8765/). Scan guide also requires local Ollama with `qwen2.5-coder:7b` installed.
- **Demo check.** Before presenting, inspect [model health](http://127.0.0.1:8765/api/health) for the loaded checkpoint, run the sample once, and ask the guide a question so the language model has time to load.
- **Pipeline entry point.** The CLI supports ingestion, preprocessing, training, threshold tuning, and evaluation. Dataset and model settings live in YAML. [Pipeline runner](scripts/run_pipeline.py) · [Configuration](configs)
- **Screenshots to capture.** Take one screenshot of the scanner, one of the actual seven-score report, and one showing an atlas entry or a contextual chat reply. Label sample scores as an example prediction.
