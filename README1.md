# Colon Histopathology Classification - Stain Augmentation Experiment

## Project summary

This project classifies colon histopathology image patches into two classes:

- **Adenocarcinoma** - class label `0` (`colon_aca`)
- **Benign tissue** - class label `1` (`colon_n`)

The original model uses EfficientNetB0 with ImageNet-pretrained weights. The future-work experiment adds mild color variation to training images to explore whether the model is less sensitive to differences in tissue staining and image appearance.

This is a research and learning project. It is not a clinical diagnostic tool and should not be used to make medical decisions.

## Future work addressed

### Stain and color augmentation

The training pipeline applies mild random changes to brightness, contrast, saturation, and hue. These changes are applied to training images only. Validation and test images remain unchanged, so evaluation is not performed on augmented copies.

The settings used in the notebook are:

| Transformation | Setting |
| --- | --- |
| Brightness | `max_delta=0.05` |
| Contrast | `0.90` to `1.10` |
| Saturation | `0.90` to `1.10` |
| Hue | `max_delta=0.02` |

Geometric augmentation is also used during training: horizontal and vertical flips, small rotations, and zoom. The color transformations use TensorFlow image augmentation functions.

## Dataset and split

The notebook downloads the public LC25000 Kaggle copy and uses its two colon tissue folders, `colon_aca` and `colon_n`. The provided split code creates a stratified split with approximately:

- 70% training images
- 15% validation images
- 15% test images

With 10,000 colon images, this is approximately 7,000 training, 1,500 validation, and 1,500 test images. Actual counts are printed by the notebook.

The split is at the image level. Similar or augmented source images may therefore occur across different splits. A stronger follow-up is to split by original image/source group, then repeat the experiment. Do not describe a random image-level split as patient-level validation.

## Model and training configuration

- Backbone: EfficientNetB0, initialized with ImageNet weights
- Input size: 224 x 224 RGB
- Output: one sigmoid probability for benign tissue
- Loss: binary cross-entropy
- Batch size: 32
- Training stages: train the classification head, then fine-tune the final backbone layers
- Learning rates: `1e-3` for the head and `1e-5` for fine-tuning
- Checkpoint selection: highest validation AUC
- Early stopping: validation AUC, patience 4
- Final classification threshold: 0.5

## How to run the experiment

Run the notebook cells in this order:

1. Install/import required packages and download the dataset.
2. Find the `colon_aca` and `colon_n` folders and build `paths` and `labels`.
3. Create the stratified train/validation/test split with seed 42.
4. Define `load_image` and the mild color augmentation function.
5. Build `train_ds_color`; build validation and test datasets without augmentation.
6. Preview a few augmented training images and confirm they still look realistic.
7. Build a fresh EfficientNetB0 model.
8. Train the head, then fine-tune the selected backbone layers.
9. Evaluate the selected checkpoint on the test set once and record the results below.

The color-augmentation run saves its best checkpoint as `best_stain_model.keras` in the notebook's working directory.

## Results

### Original model (before color augmentation)

The previously reported test confusion matrix was:

```text
[[750,   0],
 [  2, 748]]
```

This corresponds to 1,498 correct classifications out of 1,500, or **99.87% test accuracy** (rounded).

### Color-augmented model

The color-augmented model's final test score has not yet been provided in the project conversation. Fill in the values printed by the final evaluation cell:

| Metric | Before augmentation | After augmentation |
| --- | ---: | ---: |
| Test accuracy | 99.87% (previous run) | Pending |
| Test ROC-AUC | Pending / retrieve from saved results | Pending |
| Adenocarcinoma recall | Pending / retrieve from report | Pending |
| Benign recall | Pending / retrieve from report | Pending |
| Confusion matrix | `[[750, 0], [2, 748]]` | Pending |

For a valid before/after comparison, both models must be evaluated using the same `X_test`, `y_test`, and preprocessing. Prefer the validation metrics for decisions during model development. Since the test set has already been checked, avoid repeatedly changing settings to optimize its score.

## Interpretation and limitations

- The goal is to test whether mild stain variation improves robustness, not to guarantee a higher accuracy score.
- A high test score on a random patch-level split may be inflated if similar images appear in both training and test data.
- External validation on a separate dataset or source is needed to assess performance across institutions, scanners, and staining protocols.
- Accuracy should be reported with per-class precision, recall, F1, confusion matrix, and ROC-AUC.
- This image-patch classifier does not identify or outline individual cancer cells and does not establish clinical readiness.

## Suggested next steps

1. Record the augmented model's test metrics and confusion matrix in the results table.
2. Compare a similarity-aware split against the current random split.
3. If possible, evaluate on a separate histopathology dataset.
4. Use Grad-CAM or another visualization method to inspect what image regions influence predictions.

## References

- TensorFlow image augmentation guide: <https://www.tensorflow.org/tutorials/images/data_augmentation>
- LC25000 dataset repository: <https://github.com/tampapath/lung_colon_image_set>
- Research paper that motivated this project: Hanif, Raza & Mohammed, “Compact deep learning models for colon histopathology focusing performance and generalization challenges,” *Scientific Reports* 16, 5489 (2026). DOI: <https://doi.org/10.1038/s41598-026-35119-y>.
