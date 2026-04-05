# Design Document: M2-M4 Model Training Integration

## Overview

This design document specifies the architecture and implementation strategy for the comprehensive M2-M4 model training integration system. The system encompasses dataset acquisition from Kaggle and CARDD, preprocessing pipelines, training orchestration for three critical modules (M2 Vehicle Classification, M3 Part Segmentation, M4 Damage Detection), pre-trained model integration, and comprehensive validation frameworks.

### System Scope

The training integration system consists of five major subsystems:

1. **Dataset Acquisition Pipeline**: Automated discovery and download of datasets from Kaggle and CARDD
2. **Dataset Preprocessing Engine**: Format conversion, validation, splitting, and augmentation
3. **Training Orchestrator**: Unified training pipeline for M2, M3, and M4 models
4. **Model Integration Service**: Pre-trained model discovery, download, and validation from Kaggle
5. **Validation and Testing Framework**: Comprehensive model evaluation and benchmarking

### Design Goals

- **Automation**: Minimize manual intervention in dataset acquisition, preprocessing, and training
- **Reproducibility**: Ensure all training runs are reproducible with fixed seeds and versioned datasets
- **Modularity**: Each subsystem operates independently with clear interfaces
- **Production-Ready**: All trained models meet production-level performance thresholds
- **Observability**: Comprehensive logging, monitoring, and reporting throughout the pipeline

## Architecture

### High-Level System Architecture

```mermaid
flowchart TD
    subgraph ACQUISITION["Dataset Acquisition Layer"]
        KAGGLE_API[Kaggle API Client]
        CARDD_DL[CARDD Downloader]
        INTEGRITY[Integrity Validator]
    end

    subgraph PREPROCESSING["Preprocessing Engine"]
        ANALYZER[Dataset Analyzer]
        CONVERTER[Format Converter]
        SPLITTER[Dataset Splitter]
        AUGMENTOR[Augmentation Pipeline]
    end

    subgraph TRAINING["Training Orchestrator"]
        M2_TRAINER[M2 Vehicle Classifier Trainer]
        M3_TRAINER[M3 Part Segmenter Trainer]
        M4_YOLO_TRAINER[M4 YOLO Trainer]
        M4_MASKRCNN_TRAINER[M4 Mask R-CNN Trainer]
    end

    subgraph INTEGRATION["Model Integration"]
        PRETRAINED_SEARCH[Pre-trained Model Search]
        MODEL_VALIDATOR[Model Validator]
        CLASS_MAPPER[Class Mapping Layer]
    end

    subgraph VALIDATION["Validation Framework"]
        UNIT_TESTER[Unit Model Tester]
        E2E_TESTER[End-to-End Pipeline Tester]
        BENCHMARKER[Performance Benchmarker]
        REPORTER[Report Generator]
    end

    KAGGLE_API --> INTEGRITY
    CARDD_DL --> INTEGRITY
    INTEGRITY --> ANALYZER
    
    ANALYZER --> CONVERTER
    CONVERTER --> SPLITTER
    SPLITTER --> AUGMENTOR
    
    AUGMENTOR --> M2_TRAINER
    AUGMENTOR --> M3_TRAINER
    AUGMENTOR --> M4_YOLO_TRAINER
    AUGMENTOR --> M4_MASKRCNN_TRAINER
    
    PRETRAINED_SEARCH --> MODEL_VALIDATOR
    MODEL_VALIDATOR --> CLASS_MAPPER
    
    M2_TRAINER --> UNIT_TESTER
    M3_TRAINER --> UNIT_TESTER
    M4_YOLO_TRAINER --> UNIT_TESTER
    M4_MASKRCNN_TRAINER --> UNIT_TESTER
    CLASS_MAPPER --> UNIT_TESTER
    
    UNIT_TESTER --> E2E_TESTER
    E2E_TESTER --> BENCHMARKER
    BENCHMARKER --> REPORTER
```

### Component Architecture


#### Dataset Acquisition Pipeline

The Dataset Acquisition Pipeline is responsible for discovering, downloading, and validating datasets from external sources.

**Components:**

1. **KaggleAPIClient**: Wrapper around Kaggle API for dataset search and download
   - Search datasets by keywords and filters
   - Download datasets with progress tracking
   - Handle authentication and rate limiting

2. **CARDDDownloader**: Specialized downloader for CARDD dataset
   - Download from official CARDD source
   - Handle multi-part archives
   - Verify dataset completeness

3. **IntegrityValidator**: Validates downloaded datasets
   - Checksum verification (MD5/SHA256)
   - File structure validation
   - Retry logic with exponential backoff

**Interfaces:**

```python
class DatasetAcquisition:
    def search_datasets(self, query: str, filters: Dict) -> List[DatasetMetadata]
    def download_dataset(self, dataset_id: str, output_dir: Path) -> DownloadResult
    def verify_integrity(self, dataset_path: Path, expected_checksum: str) -> bool
    def get_dataset_metadata(self, dataset_path: Path) -> DatasetMetadata
```

#### Preprocessing Engine

The Preprocessing Engine transforms raw datasets into training-ready formats.

**Components:**

1. **DatasetAnalyzer**: Analyzes dataset structure and statistics
   - Detect annotation format (YOLO, COCO, Pascal VOC)
   - Extract class distributions
   - Calculate image statistics (resolution, aspect ratio)
   - Detect duplicates using perceptual hashing

2. **FormatConverter**: Converts between annotation formats
   - YOLO ↔ COCO conversion
   - Pascal VOC → YOLO/COCO
   - Normalize bounding box coordinates
   - Generate COCO JSON with proper structure

3. **DatasetSplitter**: Splits datasets into train/val/test
   - Stratified sampling to maintain class distribution
   - Fixed random seed for reproducibility
   - Handle multi-dataset merging with unique filenames

4. **AugmentationPipeline**: Configures data augmentation strategies
   - Per-model augmentation configurations
   - Albumentations integration
   - Augmentation parameter logging

**Interfaces:**

```python
class DatasetPreprocessor:
    def analyze_dataset(self, dataset_path: Path) -> DatasetAnalysis
    def convert_format(self, input_path: Path, output_format: str) -> Path
    def split_dataset(self, dataset_path: Path, splits: Dict[str, float]) -> SplitResult
    def configure_augmentation(self, model_type: str) -> AugmentationConfig
```

#### Training Orchestrator

The Training Orchestrator manages the training lifecycle for all models.

**Components:**

1. **M2VehicleTrainer**: Trains YOLOv8n classifier
   - Load YOLOv8n-cls pretrained weights
   - Configure training hyperparameters
   - Monitor training progress
   - Save checkpoints and best model

2. **M3PartSegmenterTrainer**: Trains YOLOv8m-seg
   - Load YOLOv8m-seg pretrained weights
   - Configure segmentation-specific parameters
   - Track mask mAP metrics

3. **M4YOLOTrainer**: Trains YOLOv8m detector
   - Load YOLOv8m pretrained weights
   - Configure detection parameters
   - Track box mAP metrics

4. **M4MaskRCNNTrainer**: Trains Mask R-CNN via Detectron2
   - Load Mask R-CNN R-50-FPN config
   - Configure ROI parameters
   - Track COCO metrics (AP, AP50, AP75)
   - Resume from checkpoint on failure

5. **TrainingMonitor**: Real-time training monitoring
   - Log metrics every epoch
   - Detect training anomalies (NaN, loss spikes)
   - Estimate remaining time
   - Generate TensorBoard logs

**Interfaces:**

```python
class ModelTrainer:
    def configure(self, config: TrainingConfig) -> None
    def train(self, dataset_path: Path) -> TrainingResult
    def validate(self, dataset_path: Path) -> ValidationMetrics
    def export_model(self, output_path: Path) -> None
    def resume_from_checkpoint(self, checkpoint_path: Path) -> None
```

#### Model Integration Service

The Model Integration Service discovers and integrates pre-trained models from Kaggle.

**Components:**

1. **PretrainedModelSearch**: Searches Kaggle for compatible models
   - Search by architecture and task
   - Filter by performance metrics
   - Rank by relevance

2. **ModelValidator**: Validates downloaded models
   - Load model with appropriate framework
   - Verify input/output shapes
   - Test inference on sample data

3. **ClassMappingLayer**: Handles class mapping differences
   - Detect class name mismatches
   - Create translation dictionaries
   - Apply mapping during inference

**Interfaces:**

```python
class ModelIntegration:
    def search_pretrained_models(self, task: str, architecture: str) -> List[ModelMetadata]
    def download_model(self, model_id: str, output_dir: Path) -> Path
    def validate_model(self, model_path: Path) -> ValidationResult
    def create_class_mapping(self, source_classes: List[str], target_classes: List[str]) -> Dict
```

#### Validation Framework

The Validation Framework provides comprehensive model testing and benchmarking.

**Components:**

1. **UnitModelTester**: Tests individual models
   - Evaluate on test set
   - Generate confusion matrices
   - Identify failure cases
   - Measure inference latency

2. **E2EIntegrationTester**: Tests complete pipeline
   - Run M2 → M3 → M4 pipeline
   - Verify data flow between modules
   - Test edge cases (low quality, multiple vehicles, no damage)
   - Measure end-to-end latency

3. **PerformanceBenchmarker**: Compares models
   - Trained vs pre-trained comparison
   - YOLO vs Mask R-CNN comparison
   - Model vs heuristic baseline comparison
   - Generate side-by-side visualizations

4. **ReportGenerator**: Creates comprehensive reports
   - Training summary reports
   - Performance comparison tables
   - Visualization galleries
   - Deployment checklists

**Interfaces:**

```python
class ModelValidator:
    def test_model(self, model_path: Path, test_dataset: Path) -> TestResults
    def test_pipeline(self, test_images: List[Path]) -> PipelineResults
    def benchmark_models(self, models: List[Path], test_dataset: Path) -> BenchmarkResults
    def generate_report(self, results: Dict) -> Path
```

## Components and Interfaces

### Dataset Acquisition Components

#### KaggleAPIClient

**Purpose**: Interface to Kaggle API for dataset operations

**Key Methods**:
- `search_datasets(query: str, min_size: int, tags: List[str]) -> List[DatasetInfo]`
- `download_dataset(dataset_slug: str, output_dir: Path) -> DownloadStatus`
- `get_dataset_metadata(dataset_slug: str) -> DatasetMetadata`

**Configuration**:
```python
{
    "api_key_path": "~/.kaggle/kaggle.json",
    "max_retries": 3,
    "retry_delay": 5,
    "timeout": 300
}
```

#### CARDDDownloader

**Purpose**: Download and extract CARDD dataset

**Key Methods**:
- `download_cardd(output_dir: Path) -> Path`
- `verify_cardd_structure(dataset_path: Path) -> bool`

**Expected Structure**:
```
cardd/
├── train/
│   ├── images/
│   └── annotations/
├── val/
│   ├── images/
│   └── annotations/
└── test/
    ├── images/
    └── annotations/
```

### Preprocessing Components

#### DatasetAnalyzer

**Purpose**: Analyze dataset structure and extract statistics

**Key Methods**:
- `detect_format(dataset_path: Path) -> AnnotationFormat`
- `extract_class_distribution(dataset_path: Path) -> Dict[str, int]`
- `calculate_image_stats(dataset_path: Path) -> ImageStatistics`
- `detect_duplicates(dataset_path: Path) -> List[Tuple[Path, Path]]`

**Output Structure**:
```python
{
    "format": "YOLO" | "COCO" | "PascalVOC",
    "num_images": int,
    "num_annotations": int,
    "classes": Dict[str, int],
    "image_stats": {
        "mean_width": float,
        "mean_height": float,
        "aspect_ratios": List[float]
    },
    "duplicates": List[Tuple[str, str]]
}
```

#### FormatConverter

**Purpose**: Convert between annotation formats

**Key Methods**:
- `yolo_to_coco(yolo_dir: Path, output_path: Path, class_names: List[str]) -> Path`
- `coco_to_yolo(coco_json: Path, output_dir: Path) -> Path`
- `pascalvoc_to_yolo(voc_dir: Path, output_dir: Path) -> Path`
- `normalize_bbox_coords(bbox: List[float], img_width: int, img_height: int, format: str) -> List[float]`

**YOLO Format**:
```
<class_id> <x_center> <y_center> <width> <height>
```
All coordinates normalized to [0, 1]

**COCO Format**:
```json
{
    "images": [{"id": int, "file_name": str, "width": int, "height": int}],
    "annotations": [{"id": int, "image_id": int, "category_id": int, "bbox": [x, y, w, h], "area": float, "segmentation": []}],
    "categories": [{"id": int, "name": str, "supercategory": str}]
}
```

#### DatasetSplitter

**Purpose**: Split datasets with stratification

**Key Methods**:
- `split_dataset(dataset_path: Path, splits: Dict[str, float], seed: int) -> SplitPaths`
- `stratified_split(annotations: List, splits: Dict[str, float], seed: int) -> Dict[str, List]`
- `merge_datasets(datasets: List[Path], output_dir: Path) -> Path`

**Split Configuration**:
```python
{
    "train": 0.70,
    "val": 0.20,
    "test": 0.10,
    "seed": 42,
    "stratify_by": "class"
}
```

### Training Components

#### M2VehicleTrainer

**Purpose**: Train YOLOv8n vehicle classifier

**Configuration**:
```python
{
    "model": "yolov8n-cls.pt",
    "epochs": 50,
    "batch_size": 32,
    "img_size": 224,
    "optimizer": "AdamW",
    "lr0": 0.001,
    "patience": 15,
    "save_period": 10,
    "augmentation": {
        "hsv_h": 0.015,
        "hsv_s": 0.7,
        "hsv_v": 0.4,
        "degrees": 10.0,
        "translate": 0.1,
        "scale": 0.5,
        "fliplr": 0.5
    }
}
```

**Performance Target**: Top-1 Accuracy ≥ 0.95

#### M3PartSegmenterTrainer

**Purpose**: Train YOLOv8m-seg part segmenter

**Configuration**:
```python
{
    "model": "yolov8m-seg.pt",
    "epochs": 100,
    "batch_size": 8,
    "img_size": 640,
    "optimizer": "AdamW",
    "lr0": 0.001,
    "patience": 20,
    "save_period": 10,
    "augmentation": {
        "mosaic": 1.0,
        "mixup": 0.1,
        "hsv_h": 0.015,
        "hsv_s": 0.7,
        "hsv_v": 0.4,
        "degrees": 0.0,
        "translate": 0.1,
        "scale": 0.5,
        "fliplr": 0.5
    }
}
```

**Performance Target**: Mask mAP50 ≥ 0.70

#### M4YOLOTrainer

**Purpose**: Train YOLOv8m damage detector

**Configuration**:
```python
{
    "model": "yolov8m.pt",
    "epochs": 100,
    "batch_size": 8,
    "img_size": 640,
    "optimizer": "AdamW",
    "lr0": 0.001,
    "patience": 20,
    "save_period": 10,
    "classes": ["dent", "scratch", "crack", "shatter", "deformation", "paint_damage", "glass_damage"],
    "augmentation": {
        "mosaic": 1.0,
        "mixup": 0.0,
        "hsv_h": 0.015,
        "hsv_s": 0.7,
        "hsv_v": 0.4,
        "degrees": 0.0,
        "translate": 0.1,
        "scale": 0.5,
        "fliplr": 0.5
    }
}
```

**Performance Target**: Box mAP50 ≥ 0.75

#### M4MaskRCNNTrainer

**Purpose**: Train Mask R-CNN damage detector with instance segmentation

**Configuration**:
```python
{
    "base_config": "COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml",
    "num_classes": 7,
    "max_iter": 20000,
    "batch_size": 4,
    "base_lr": 0.001,
    "lr_decay_steps": [12000, 16000],
    "warmup_iters": 500,
    "roi_batch_size_per_image": 256,
    "checkpoint_period": 2000,
    "eval_period": 2000
}
```

**Performance Target**: Instance Segmentation AP50 ≥ 0.35

## Data Models

### Dataset Metadata

```python
@dataclass
class DatasetMetadata:
    dataset_id: str
    name: str
    source: str  # "kaggle" | "cardd" | "custom"
    download_url: str
    size_bytes: int
    num_images: int
    num_classes: int
    class_names: List[str]
    annotation_format: str
    download_date: datetime
    checksum: str
    local_path: Path
```

### Training Configuration

```python
@dataclass
class TrainingConfig:
    model_name: str
    model_architecture: str
    pretrained_weights: Path
    dataset_path: Path
    output_dir: Path
    epochs: int
    batch_size: int
    img_size: int
    optimizer: str
    learning_rate: float
    patience: int
    save_period: int
    augmentation: Dict[str, Any]
    device: str  # "cuda" | "cpu"
    seed: int
```

### Training Result

```python
@dataclass
class TrainingResult:
    model_path: Path
    best_epoch: int
    final_metrics: Dict[str, float]
    training_time_seconds: float
    total_epochs: int
    early_stopped: bool
    checkpoint_paths: List[Path]
    log_path: Path
```

### Validation Metrics

```python
@dataclass
class ValidationMetrics:
    # Classification metrics
    top1_accuracy: Optional[float]
    top5_accuracy: Optional[float]
    per_class_f1: Optional[Dict[str, float]]
    
    # Detection metrics
    map50: Optional[float]
    map50_95: Optional[float]
    precision: Optional[float]
    recall: Optional[float]
    
    # Segmentation metrics
    mask_ap: Optional[float]
    mask_iou: Optional[float]
    
    # Performance metrics
    inference_time_ms: float
    model_size_mb: float
    
    # Failure analysis
    failure_cases: List[Path]
    confusion_matrix: Optional[np.ndarray]
```

## Data Flow

### Dataset Acquisition Flow

```mermaid
sequenceDiagram
    participant User
    participant Orchestrator
    participant KaggleAPI
    participant CARDDDownloader
    participant Validator
    participant Storage

    User->>Orchestrator: Start dataset acquisition
    Orchestrator->>KaggleAPI: Search vehicle datasets
    KaggleAPI-->>Orchestrator: Dataset list
    Orchestrator->>KaggleAPI: Download selected datasets
    KaggleAPI-->>Storage: Save raw datasets
    
    Orchestrator->>CARDDDownloader: Download CARDD
    CARDDDownloader-->>Storage: Save CARDD dataset
    
    Orchestrator->>Validator: Verify all datasets
    Validator->>Storage: Check checksums
    Validator-->>Orchestrator: Validation results
    Orchestrator-->>User: Acquisition complete
```

### Preprocessing Flow

```mermaid
sequenceDiagram
    participant Orchestrator
    participant Analyzer
    participant Converter
    participant Splitter
    participant Storage

    Orchestrator->>Analyzer: Analyze raw datasets
    Analyzer->>Storage: Read dataset files
    Analyzer-->>Orchestrator: Dataset analysis
    
    Orchestrator->>Converter: Convert to target formats
    Converter->>Storage: Read raw annotations
    Converter->>Storage: Write converted annotations
    Converter-->>Orchestrator: Conversion complete
    
    Orchestrator->>Splitter: Split datasets
    Splitter->>Storage: Read converted datasets
    Splitter->>Storage: Write train/val/test splits
    Splitter-->>Orchestrator: Split complete
```

### Training Flow

```mermaid
sequenceDiagram
    participant Orchestrator
    participant Trainer
    participant Monitor
    participant Storage
    participant GPU

    Orchestrator->>Trainer: Start training
    Trainer->>Storage: Load dataset
    Trainer->>GPU: Initialize model
    
    loop Each Epoch
        Trainer->>GPU: Train batch
        GPU-->>Trainer: Loss & metrics
        Trainer->>Monitor: Log metrics
        Monitor->>Storage: Save logs
        
        alt Validation epoch
            Trainer->>GPU: Validate
            GPU-->>Trainer: Validation metrics
            Trainer->>Storage: Save checkpoint
        end
        
        alt Early stopping triggered
            Trainer->>Storage: Save best model
            Trainer-->>Orchestrator: Training complete
        end
    end
    
    Trainer->>Storage: Save final model
    Trainer-->>Orchestrator: Training complete
```

### End-to-End Pipeline Flow

```mermaid
sequenceDiagram
    participant Input
    participant M2
    participant M3
    participant M4_YOLO
    participant M4_MaskRCNN
    participant Output

    Input->>M2: Vehicle image
    M2->>M2: Classify vehicle type
    M2->>M3: Image + vehicle type
    
    M3->>M3: Segment parts
    M3->>M4_YOLO: Image + parts
    M3->>M4_MaskRCNN: Image + parts
    
    par Dual Detection
        M4_YOLO->>M4_YOLO: Detect damage (YOLO)
        M4_MaskRCNN->>M4_MaskRCNN: Detect damage (Mask R-CNN)
    end
    
    M4_YOLO->>Output: YOLO detections
    M4_MaskRCNN->>Output: Mask R-CNN detections
    Output->>Output: Merge & compare results
    Output-->>Input: Final damage analysis
```

## Error Handling

### Dataset Acquisition Errors

**Error Types**:
1. Network failures during download
2. Invalid API credentials
3. Checksum mismatch
4. Insufficient disk space
5. Corrupted archives

**Handling Strategy**:
```python
def download_with_retry(dataset_id: str, max_retries: int = 3) -> Path:
    for attempt in range(max_retries):
        try:
            path = download_dataset(dataset_id)
            if verify_checksum(path):
                return path
            else:
                logger.warning(f"Checksum mismatch, retry {attempt + 1}/{max_retries}")
        except NetworkError as e:
            wait_time = 2 ** attempt  # Exponential backoff
            logger.error(f"Download failed: {e}, retrying in {wait_time}s")
            time.sleep(wait_time)
    raise DatasetAcquisitionError(f"Failed to download {dataset_id} after {max_retries} attempts")
```

### Preprocessing Errors

**Error Types**:
1. Unsupported annotation format
2. Missing annotation files
3. Invalid bounding box coordinates
4. Class name conflicts during merging

**Handling Strategy**:
- Validate all annotations before conversion
- Skip invalid annotations with logging
- Apply semantic merging rules for class conflicts
- Generate detailed error reports

```python
def convert_annotation_safe(annotation: Dict) -> Optional[Dict]:
    try:
        validate_annotation(annotation)
        return convert_annotation(annotation)
    except ValidationError as e:
        logger.warning(f"Skipping invalid annotation: {e}")
        return None
```

### Training Errors

**Error Types**:
1. Out of memory (OOM)
2. NaN loss values
3. Gradient explosions
4. Checkpoint corruption
5. Power loss / system crash

**Handling Strategy**:
```python
def train_with_recovery(config: TrainingConfig) -> TrainingResult:
    # Check for existing checkpoint
    checkpoint = find_latest_checkpoint(config.output_dir)
    if checkpoint:
        logger.info(f"Resuming from checkpoint: {checkpoint}")
        model = load_checkpoint(checkpoint)
        start_epoch = checkpoint.epoch + 1
    else:
        model = initialize_model(config)
        start_epoch = 0
    
    try:
        for epoch in range(start_epoch, config.epochs):
            metrics = train_epoch(model, epoch)
            
            # Detect anomalies
            if math.isnan(metrics['loss']):
                raise TrainingAnomalyError("NaN loss detected")
            
            if epoch % config.save_period == 0:
                save_checkpoint(model, epoch, metrics)
                
    except (OOMError, TrainingAnomalyError) as e:
        logger.error(f"Training error: {e}")
        # Save emergency checkpoint
        save_checkpoint(model, epoch, metrics, emergency=True)
        raise
```

### Model Integration Errors

**Error Types**:
1. Incompatible model architecture
2. Missing model weights
3. Class mapping mismatches
4. Framework version conflicts

**Handling Strategy**:
- Validate model before integration
- Create compatibility layer for class mappings
- Log detailed error information
- Fallback to training from scratch if integration fails

```python
def integrate_pretrained_model(model_path: Path) -> Optional[Model]:
    try:
        model = load_model(model_path)
        validate_model_compatibility(model)
        return model
    except IncompatibleModelError as e:
        logger.warning(f"Cannot integrate model: {e}")
        logger.info("Falling back to training from scratch")
        return None
```

## Performance Optimization

### Dataset Loading Optimization

**Strategies**:
1. **Parallel Data Loading**: Use multiple workers for data loading
2. **Caching**: Cache preprocessed images in memory
3. **Prefetching**: Prefetch next batch while training current batch
4. **Mixed Precision**: Use FP16 for faster training

```python
DataLoader(
    dataset,
    batch_size=batch_size,
    num_workers=8,  # Parallel loading
    pin_memory=True,  # Faster GPU transfer
    prefetch_factor=2,  # Prefetch 2 batches
    persistent_workers=True  # Keep workers alive
)
```

### Training Optimization

**Strategies**:
1. **Gradient Accumulation**: Simulate larger batch sizes
2. **Automatic Mixed Precision (AMP)**: Reduce memory usage
3. **Gradient Checkpointing**: Trade compute for memory
4. **Distributed Training**: Multi-GPU training

```python
# Gradient accumulation
accumulation_steps = 4
for i, batch in enumerate(dataloader):
    loss = model(batch) / accumulation_steps
    loss.backward()
    
    if (i + 1) % accumulation_steps == 0:
        optimizer.step()
        optimizer.zero_grad()

# Mixed precision
scaler = torch.cuda.amp.GradScaler()
with torch.cuda.amp.autocast():
    loss = model(batch)
scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()
```

### Inference Optimization

**Strategies**:
1. **Model Quantization**: INT8 quantization for faster inference
2. **TensorRT Optimization**: Convert to TensorRT for NVIDIA GPUs
3. **Batch Inference**: Process multiple images together
4. **Model Pruning**: Remove redundant weights

```python
# Export to ONNX for optimization
model.export(format='onnx', dynamic=True, simplify=True)

# TensorRT conversion
model.export(format='engine', half=True)  # FP16 TensorRT
```

### Storage Optimization

**Strategies**:
1. **Dataset Compression**: Use efficient image formats (WebP, JPEG with quality 95)
2. **Incremental Downloads**: Resume interrupted downloads
3. **Deduplication**: Remove duplicate images
4. **Lazy Loading**: Load images on-demand

## Deployment and Integration

### Model Deployment Strategy

**Deployment Steps**:
1. Export trained models to production format (.pt files)
2. Copy models to `backend/models/` directory
3. Update model metadata files
4. Update `.setup_done` marker
5. Restart backend services

**Model Naming Convention**:
```
yolov8n_vehicle_classifier.pt
yolov8m_parts_seg.pt
yolov8m_damage_detection_v1.pt
maskrcnn_damage_v1.pth
```

### Integration with Existing Services

**Service Integration Points**:

1. **VehicleClassifier Service** (`backend/app/services/vehicle_classifier.py`)
   - Load M2 trained model
   - Replace or supplement existing classifier
   - Maintain backward compatibility

2. **PartSegmenter Service** (`backend/app/services/part_segmenter.py`)
   - Load M3 trained model
   - Fallback to heuristic if model unavailable

3. **DamageAnalyzer Service** (`backend/app/services/damage_analyzer.py`)
   - Load both M4 YOLO and Mask R-CNN models
   - Implement dual-model inference
   - Compare and merge results

**Integration Testing**:
```python
def test_model_integration():
    # Test M2 integration
    classifier = VehicleClassifier("backend/models/yolov8n_vehicle_classifier.pt")
    assert classifier.is_available()
    result = classifier.classify("test_image.jpg")
    assert result is not None
    
    # Test M3 integration
    segmenter = PartSegmenter("backend/models/yolov8m_parts_seg.pt")
    assert segmenter.is_available()
    parts = segmenter.segment(test_image)
    assert len(parts) > 0
    
    # Test M4 integration
    analyzer = DamageAnalyzer()
    assert analyzer.is_available()
    damages = analyzer.analyze(test_image, parts)
    assert damages is not None
```

### Rollback Strategy

**Rollback Procedure**:
1. Keep previous model versions in `backend/models/archive/`
2. Maintain model version registry
3. Quick rollback by swapping model files
4. Automated rollback on performance degradation

```python
def rollback_model(model_name: str, target_version: str):
    current_path = Path(f"backend/models/{model_name}.pt")
    archive_path = Path(f"backend/models/archive/{model_name}_v{target_version}.pt")
    
    if archive_path.exists():
        # Backup current model
        backup_path = Path(f"backend/models/archive/{model_name}_backup.pt")
        shutil.copy(current_path, backup_path)
        
        # Restore target version
        shutil.copy(archive_path, current_path)
        logger.info(f"Rolled back {model_name} to version {target_version}")
    else:
        raise RollbackError(f"Version {target_version} not found in archive")
```

