# Requirements Document

## Introduction

This document specifies requirements for the comprehensive integration and training of Modules 2, 3, and 4 (M2-M4) of the AI Automated Insurance Survey Agent. The system shall acquire production-grade datasets from Kaggle and CARDD, preprocess them according to YOLO and Mask R-CNN specifications, train all models to production-level performance, integrate pre-trained models where available, and ensure end-to-end functionality with comprehensive testing and validation.

The scope includes: dataset acquisition and preprocessing, model training for vehicle classification (M2), part segmentation (M3), and damage detection (M4), integration of existing pre-trained models, production-level testing, and performance analysis.

## Glossary

- **M2_Vehicle_Classifier**: Module 2 - Vehicle identification system that classifies Indian vehicle types (car, bus, truck, motorcycle, auto-rickshaw, van)
- **M3_Part_Segmenter**: Module 3 - Part segmentation system that identifies and segments vehicle parts (bumper, door, hood, fender, windshield, etc.)
- **M4_Damage_Analyzer**: Dual-model damage detection system using both YOLOv8m and Mask R-CNN
- **Dataset_Preprocessor**: System component that transforms raw datasets into YOLO and COCO formats
- **Training_Pipeline**: Automated training orchestrator for all M2-M4 models
- **Model_Integrator**: System that downloads and integrates pre-trained models from Kaggle
- **Validation_System**: Testing and analysis framework for trained models
- **CARDD**: Car Damage Detection Dataset - standard benchmark dataset
- **Kaggle_API**: Kaggle's dataset and model download interface
- **YOLO_Format**: YOLOv8 training data format (images + txt labels)
- **COCO_Format**: Common Objects in Context format for instance segmentation
- **Production_Level**: Model performance meeting minimum thresholds (mAP50 ≥ 0.75 for detection, Top-1 accuracy ≥ 0.95 for classification)

## Requirements

### Requirement 1: Dataset Discovery and Acquisition

**User Story:** As a machine learning engineer, I want to automatically discover and download relevant datasets from Kaggle and CARDD, so that I have production-quality training data for M2-M4 modules.

#### Acceptance Criteria

1. THE Dataset_Preprocessor SHALL search Kaggle for vehicle classification datasets containing Indian vehicle types
2. THE Dataset_Preprocessor SHALL search Kaggle for car damage detection datasets with at least 10,000 images
3. THE Dataset_Preprocessor SHALL search Kaggle for car part segmentation datasets with instance masks
4. WHEN a relevant dataset is found, THE Dataset_Preprocessor SHALL download it using the Kaggle API
5. THE Dataset_Preprocessor SHALL download the CARDD dataset from the official source
6. WHEN downloading datasets, THE Dataset_Preprocessor SHALL verify file integrity using checksums
7. THE Dataset_Preprocessor SHALL store raw datasets in backend/datasets/raw/ with organized subdirectories
8. WHEN a dataset download fails, THE Dataset_Preprocessor SHALL retry up to 3 times with exponential backoff
9. THE Dataset_Preprocessor SHALL log all dataset metadata including source URL, download date, size, and class distribution

### Requirement 2: Dataset Analysis and Validation

**User Story:** As a machine learning engineer, I want to analyze downloaded datasets to understand their structure and quality, so that I can ensure they meet training requirements.

#### Acceptance Criteria

1. WHEN a dataset is downloaded, THE Dataset_Preprocessor SHALL analyze its directory structure
2. THE Dataset_Preprocessor SHALL identify the annotation format (YOLO, COCO, Pascal VOC, or custom)
3. THE Dataset_Preprocessor SHALL extract and report class distributions for all datasets
4. THE Dataset_Preprocessor SHALL calculate dataset statistics including image count, resolution distribution, and aspect ratios
5. WHEN duplicate images are detected, THE Dataset_Preprocessor SHALL report them with file hashes
6. THE Dataset_Preprocessor SHALL validate that vehicle classification datasets contain at least 500 images per class
7. THE Dataset_Preprocessor SHALL validate that damage detection datasets contain at least 7 damage types
8. THE Dataset_Preprocessor SHALL validate that part segmentation datasets contain instance masks
9. WHEN a dataset fails validation, THE Dataset_Preprocessor SHALL generate a detailed validation report

### Requirement 3: Dataset Preprocessing and Format Conversion

**User Story:** As a machine learning engineer, I want to convert all datasets to standardized YOLO and COCO formats, so that they can be used for training YOLOv8 and Mask R-CNN models.

#### Acceptance Criteria

1. THE Dataset_Preprocessor SHALL convert all vehicle classification datasets to YOLOv8 classification format
2. THE Dataset_Preprocessor SHALL convert all damage detection datasets to YOLO detection format with bounding boxes
3. THE Dataset_Preprocessor SHALL convert all part segmentation datasets to COCO instance segmentation format
4. WHEN converting formats, THE Dataset_Preprocessor SHALL preserve all class labels and annotations
5. THE Dataset_Preprocessor SHALL normalize bounding box coordinates to YOLO format (x_center, y_center, width, height) in range 0-1
6. THE Dataset_Preprocessor SHALL generate COCO JSON files with image metadata, annotations, and category definitions
7. THE Dataset_Preprocessor SHALL create unified class mappings for merged datasets
8. WHEN class names conflict across datasets, THE Dataset_Preprocessor SHALL apply semantic merging rules
9. THE Dataset_Preprocessor SHALL generate data.yaml files for YOLO training with correct paths and class names

### Requirement 4: Dataset Splitting and Organization

**User Story:** As a machine learning engineer, I want datasets split into train/validation/test sets with proper stratification, so that model evaluation is reliable and unbiased.

#### Acceptance Criteria

1. THE Dataset_Preprocessor SHALL split all datasets into 70% train, 20% validation, and 10% test sets
2. WHEN splitting datasets, THE Dataset_Preprocessor SHALL use stratified sampling to maintain class distribution
3. THE Dataset_Preprocessor SHALL use a fixed random seed (42) for reproducible splits
4. THE Dataset_Preprocessor SHALL ensure no image appears in multiple splits
5. THE Dataset_Preprocessor SHALL organize split datasets in backend/datasets/prepared/ with train/val/test subdirectories
6. THE Dataset_Preprocessor SHALL create separate directory structures for vehicle_classification, damage_detection, and part_segmentation
7. WHEN merging multiple datasets, THE Dataset_Preprocessor SHALL assign unique filenames to prevent collisions
8. THE Dataset_Preprocessor SHALL generate split statistics reports showing class distribution per split

### Requirement 5: M2 Vehicle Classification Model Training

**User Story:** As a machine learning engineer, I want to train a YOLOv8n classifier on Indian vehicle datasets, so that the system can accurately identify vehicle types.

#### Acceptance Criteria

1. THE Training_Pipeline SHALL train YOLOv8n-cls on the prepared vehicle classification dataset
2. THE Training_Pipeline SHALL train for a minimum of 50 epochs with early stopping patience of 15 epochs
3. THE Training_Pipeline SHALL use AdamW optimizer with learning rate 0.001
4. THE Training_Pipeline SHALL use batch size 32 and image size 224x224
5. THE Training_Pipeline SHALL apply data augmentation including horizontal flip, HSV adjustment, and rotation
6. THE Training_Pipeline SHALL save checkpoints every 10 epochs to backend/runs/vehicle_classification/
7. WHEN training completes, THE Training_Pipeline SHALL achieve Top-1 accuracy ≥ 0.95 on the test set
8. THE Training_Pipeline SHALL copy the best model weights to backend/models/yolov8n_vehicle_classifier.pt
9. THE Training_Pipeline SHALL generate training plots including loss curves, accuracy curves, and confusion matrix

### Requirement 6: M3 Part Segmentation Model Training

**User Story:** As a machine learning engineer, I want to train a YOLOv8m-seg model on car part datasets, so that the system can segment individual vehicle parts.

#### Acceptance Criteria

1. THE Training_Pipeline SHALL train YOLOv8m-seg on the prepared part segmentation dataset
2. THE Training_Pipeline SHALL train for a minimum of 100 epochs with early stopping patience of 20 epochs
3. THE Training_Pipeline SHALL use AdamW optimizer with learning rate 0.001
4. THE Training_Pipeline SHALL use batch size 8 and image size 640x640
5. THE Training_Pipeline SHALL apply data augmentation including mosaic, mixup, HSV adjustment, and scaling
6. THE Training_Pipeline SHALL save checkpoints every 10 epochs to backend/runs/part_segmentation/
7. WHEN training completes, THE Training_Pipeline SHALL achieve mAP50 ≥ 0.70 for segmentation masks
8. THE Training_Pipeline SHALL copy the best model weights to backend/models/yolov8m_parts_seg.pt
9. THE Training_Pipeline SHALL generate validation results with per-class mAP and IoU metrics

### Requirement 7: M4 Damage Detection YOLO Model Training

**User Story:** As a machine learning engineer, I want to train a YOLOv8m detector on damage datasets, so that the system can detect and classify vehicle damage.

#### Acceptance Criteria

1. THE Training_Pipeline SHALL train YOLOv8m on the prepared damage detection dataset
2. THE Training_Pipeline SHALL train for a minimum of 100 epochs with early stopping patience of 20 epochs
3. THE Training_Pipeline SHALL use AdamW optimizer with learning rate 0.001
4. THE Training_Pipeline SHALL use batch size 8 and image size 640x640
5. THE Training_Pipeline SHALL train on 7 damage classes: dent, scratch, crack, shatter, deformation, paint_damage, glass_damage
6. THE Training_Pipeline SHALL save checkpoints every 10 epochs to backend/runs/damage_detection/
7. WHEN training completes, THE Training_Pipeline SHALL achieve mAP50 ≥ 0.75 on the test set
8. THE Training_Pipeline SHALL copy the best model weights to backend/models/yolov8m_damage_detection_v1.pt
9. THE Training_Pipeline SHALL generate per-class precision-recall curves

### Requirement 8: M4 Damage Detection Mask R-CNN Model Training

**User Story:** As a machine learning engineer, I want to train a Mask R-CNN model on damage datasets with instance segmentation, so that the system has a dual-model damage detection capability.

#### Acceptance Criteria

1. THE Training_Pipeline SHALL train Mask R-CNN R-50-FPN on the COCO-format damage segmentation dataset
2. THE Training_Pipeline SHALL train for 20,000 iterations with learning rate decay at 12,000 and 16,000 iterations
3. THE Training_Pipeline SHALL use batch size 4 with 256 ROIs per image
4. THE Training_Pipeline SHALL use base learning rate 0.001 with warmup for 500 iterations
5. THE Training_Pipeline SHALL train on 7 damage classes matching the YOLO model
6. THE Training_Pipeline SHALL save checkpoints every 2,000 iterations to backend/runs/maskrcnn/merged_output/
7. WHEN training completes, THE Training_Pipeline SHALL achieve AP50 ≥ 0.35 for instance segmentation
8. THE Training_Pipeline SHALL evaluate on COCO metrics including AP, AP50, AP75, and per-class AP
9. WHEN power loss occurs during training, THE Training_Pipeline SHALL resume from the latest checkpoint automatically

### Requirement 9: Pre-trained Model Integration from Kaggle

**User Story:** As a machine learning engineer, I want to download and integrate existing pre-trained models from Kaggle, so that I can leverage community models and reduce training time.

#### Acceptance Criteria

1. THE Model_Integrator SHALL search Kaggle for pre-trained vehicle classification models compatible with YOLOv8
2. THE Model_Integrator SHALL search Kaggle for pre-trained car damage detection models
3. THE Model_Integrator SHALL search Kaggle for pre-trained car part segmentation models
4. WHEN a compatible pre-trained model is found, THE Model_Integrator SHALL download it using the Kaggle API
5. THE Model_Integrator SHALL validate downloaded models by loading them with the appropriate framework
6. THE Model_Integrator SHALL verify that pre-trained models have compatible class mappings
7. WHEN class mappings differ, THE Model_Integrator SHALL create a class mapping translation layer
8. THE Model_Integrator SHALL copy validated pre-trained models to backend/models/ with descriptive names
9. THE Model_Integrator SHALL log model metadata including source, architecture, training dataset, and performance metrics

### Requirement 10: Model Validation and Performance Testing

**User Story:** As a machine learning engineer, I want to validate all trained and integrated models on held-out test sets, so that I can verify they meet production-level performance requirements.

#### Acceptance Criteria

1. THE Validation_System SHALL evaluate M2_Vehicle_Classifier on the vehicle classification test set
2. THE Validation_System SHALL evaluate M3_Part_Segmenter on the part segmentation test set
3. THE Validation_System SHALL evaluate both M4 damage detection models (YOLO and Mask R-CNN) on the damage test set
4. WHEN evaluating classification models, THE Validation_System SHALL report Top-1 accuracy, Top-5 accuracy, and per-class F1 scores
5. WHEN evaluating detection models, THE Validation_System SHALL report mAP50, mAP50-95, precision, recall, and inference time
6. WHEN evaluating segmentation models, THE Validation_System SHALL report mask AP, box AP, and mask IoU
7. THE Validation_System SHALL generate confusion matrices for all classification and detection tasks
8. THE Validation_System SHALL identify failure cases and save them with predictions for manual review
9. WHEN a model fails to meet performance thresholds, THE Validation_System SHALL generate a detailed failure analysis report

### Requirement 11: End-to-End Pipeline Integration Testing

**User Story:** As a system integrator, I want to test the complete M2-M4 pipeline with real images, so that I can verify all modules work together correctly.

#### Acceptance Criteria

1. THE Validation_System SHALL run end-to-end tests with sample vehicle damage images
2. THE Validation_System SHALL verify that M2_Vehicle_Classifier produces valid vehicle type predictions
3. THE Validation_System SHALL verify that M3_Part_Segmenter produces part segmentation masks
4. THE Validation_System SHALL verify that M4_Damage_Analyzer produces damage detections with both YOLO and Mask R-CNN
5. WHEN running end-to-end tests, THE Validation_System SHALL measure total pipeline latency
6. THE Validation_System SHALL verify that damage detections are correctly assigned to segmented parts
7. THE Validation_System SHALL verify that severity scores are computed for all detected damages
8. THE Validation_System SHALL test the pipeline with edge cases including low-quality images, multiple vehicles, and no damage
9. WHEN pipeline errors occur, THE Validation_System SHALL log detailed error traces with module-level diagnostics

### Requirement 12: Model Performance Benchmarking

**User Story:** As a machine learning engineer, I want to benchmark trained models against pre-trained models and baseline heuristics, so that I can select the best-performing models for production.

#### Acceptance Criteria

1. THE Validation_System SHALL compare trained M2 model against pre-trained Kaggle models on the same test set
2. THE Validation_System SHALL compare YOLOv8m damage detection against Mask R-CNN on the same test set
3. THE Validation_System SHALL compare trained models against heuristic fallback methods
4. WHEN comparing models, THE Validation_System SHALL report accuracy, inference time, and model size
5. THE Validation_System SHALL generate side-by-side prediction visualizations for qualitative comparison
6. THE Validation_System SHALL identify cases where pre-trained models outperform trained models
7. THE Validation_System SHALL identify cases where trained models outperform pre-trained models
8. THE Validation_System SHALL recommend the best model for each module based on performance metrics
9. THE Validation_System SHALL generate a comprehensive benchmarking report with recommendations

### Requirement 13: Training Monitoring and Logging

**User Story:** As a machine learning engineer, I want real-time monitoring of training progress, so that I can detect issues early and optimize hyperparameters.

#### Acceptance Criteria

1. THE Training_Pipeline SHALL log training metrics every epoch including loss, accuracy, and learning rate
2. THE Training_Pipeline SHALL save training logs to backend/runs/{module_name}/logs/
3. THE Training_Pipeline SHALL display real-time training progress with progress bars
4. WHEN GPU is available, THE Training_Pipeline SHALL log GPU utilization and memory usage
5. THE Training_Pipeline SHALL detect training anomalies including loss spikes, NaN values, and gradient explosions
6. WHEN training anomalies are detected, THE Training_Pipeline SHALL send alerts and optionally pause training
7. THE Training_Pipeline SHALL estimate remaining training time based on current epoch duration
8. THE Training_Pipeline SHALL save intermediate validation results for tracking model improvement
9. THE Training_Pipeline SHALL generate TensorBoard-compatible logs for visualization

### Requirement 14: Dataset Augmentation and Balancing

**User Story:** As a machine learning engineer, I want to apply data augmentation and class balancing, so that models generalize well and handle class imbalance.

#### Acceptance Criteria

1. WHEN training M2_Vehicle_Classifier, THE Training_Pipeline SHALL apply horizontal flip, rotation, HSV adjustment, and random crop
2. WHEN training M3_Part_Segmenter, THE Training_Pipeline SHALL apply mosaic, mixup, scaling, translation, and HSV adjustment
3. WHEN training M4_Damage_Analyzer, THE Training_Pipeline SHALL apply the same augmentations as M3
4. THE Dataset_Preprocessor SHALL detect class imbalance when any class has fewer than 50% of the median class count
5. WHEN class imbalance is detected, THE Dataset_Preprocessor SHALL apply oversampling to minority classes
6. THE Dataset_Preprocessor SHALL apply weighted sampling during training to balance class representation
7. THE Training_Pipeline SHALL disable augmentation during validation and testing
8. THE Training_Pipeline SHALL log augmentation parameters for reproducibility

### Requirement 15: Model Export and Deployment Preparation

**User Story:** As a deployment engineer, I want trained models exported in production-ready formats, so that they can be deployed to the backend services.

#### Acceptance Criteria

1. WHEN training completes successfully, THE Training_Pipeline SHALL export models in PyTorch .pt format
2. THE Training_Pipeline SHALL copy best model weights to backend/models/ with standardized naming
3. THE Training_Pipeline SHALL generate model metadata files including architecture, input size, class names, and performance metrics
4. THE Training_Pipeline SHALL verify that exported models can be loaded by the corresponding service classes
5. THE Training_Pipeline SHALL test exported models with sample inputs to verify inference works
6. THE Training_Pipeline SHALL measure and log inference latency for exported models
7. THE Training_Pipeline SHALL create a deployment checklist documenting model versions and performance
8. WHEN models are exported, THE Training_Pipeline SHALL update the .setup_done marker file in backend/models/

### Requirement 16: Comprehensive Documentation and Reporting

**User Story:** As a project stakeholder, I want comprehensive documentation of the training process and results, so that I can understand model capabilities and limitations.

#### Acceptance Criteria

1. THE Training_Pipeline SHALL generate a training summary report for each module
2. THE Training_Pipeline SHALL document dataset sources, sizes, and preprocessing steps
3. THE Training_Pipeline SHALL document training hyperparameters and augmentation strategies
4. THE Training_Pipeline SHALL document final model performance metrics on all splits
5. THE Training_Pipeline SHALL generate visualizations including training curves, confusion matrices, and prediction samples
6. THE Training_Pipeline SHALL document known failure cases and model limitations
7. THE Training_Pipeline SHALL generate a deployment guide with model loading instructions
8. THE Training_Pipeline SHALL create a model comparison table showing all trained and pre-trained models
9. THE Training_Pipeline SHALL generate an executive summary with key findings and recommendations
