# ConserVision: Exploratory Data Analysis

## 1. Objective

## Initial Observations

- Successfully merged train_features and train_labels.
- Training dataset contains 16,488 labeled images.
- No missing values were detected.
- Labels are stored in one-hot encoded format.
- Each sample contains an image path and its corresponding camera trap site.

### Key Observation

- Each camera trap site contains, on average, only 4.2 of the 8 species.
- This suggests that species distributions vary substantially across sites.
- Consequently, a model trained with random image splits may learn site-specific background cues rather than species-specific visual features.
- This observation supports using GroupKFold based on site and motivates exploring domain generalization techniques.

## Dataset Overview

- Number of training images:
- Number of testing images:
- Number of camera trap sites:
- Number of target classes:

### Findings
- Dataset contains 16,488 labeled images.
- Training data comes from 148 unique camera trap sites.
- The dataset is relatively well-balanced across the eight classes.
- The least frequent class is **hog (~5.9%)**.
- The most frequent class is **monkey_prosimian (~15.1%)**.
- Blank images account for only **13.4%** of the training data.
- Class imbalance is mild and should not significantly affect the baseline model.
- Site distribution is highly imbalanced (1–1132 images).
- Each site contains only about 4.2 species on average, suggesting substantial domain shift.

## Visual Inspection

Random samples from the dataset reveal several important characteristics:

- Object size varies considerably. Some animals occupy a large portion of the frame, while others appear very small and are difficult to distinguish.
- Images were captured under different lighting conditions, including daytime, nighttime, and low-light environments.
- Many nighttime images were captured using infrared/night-vision cameras, producing grayscale images.
- Some images exhibit a strong yellow or brown color cast, likely caused by different camera sensors, lighting conditions, or white balance settings.
- Backgrounds vary substantially across camera trap sites, including differences in vegetation, terrain, illumination, and camera placement.


## Overall Conclusions

The primary challenge of this competition is not severe class imbalance, but strong domain shift across camera trap sites.

Images differ substantially in lighting conditions, camera sensors, backgrounds, and object scale. Furthermore, the training and testing sets contain completely disjoint camera trap sites, making generalization the central challenge.

Therefore:

- GroupKFold based on `site` should be used for validation.
- A simple CNN baseline should be established before exploring more advanced approaches.
- Future experiments may investigate domain generalization or meta-learning techniques once a reliable baseline has been established.

