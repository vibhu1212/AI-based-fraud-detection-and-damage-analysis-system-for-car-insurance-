# PowerShell script to download PII detection models
# Run this from backend directory: .\download_pii_models.ps1

Write-Host "=" -NoNewline -ForegroundColor Cyan
Write-Host ("=" * 79) -ForegroundColor Cyan
Write-Host "PII DETECTION MODELS DOWNLOADER" -ForegroundColor Cyan
Write-Host "=" -NoNewline -ForegroundColor Cyan
Write-Host ("=" * 79) -ForegroundColor Cyan
Write-Host ""

$modelsDir = "models"
if (-not (Test-Path $modelsDir)) {
    New-Item -ItemType Directory -Path $modelsDir | Out-Null
}

Write-Host "Target directory: $modelsDir" -ForegroundColor Yellow
Write-Host ""

# Function to download file
function Download-Model {
    param(
        [string]$Url,
        [string]$OutputFile,
        [string]$ModelName
    )
    
    $outputPath = Join-Path $modelsDir $OutputFile
    
    if (Test-Path $outputPath) {
        $size = (Get-Item $outputPath).Length / 1MB
        Write-Host "✓ $ModelName already exists ($([math]::Round($size, 1)) MB)" -ForegroundColor Green
        return $true
    }
    
    Write-Host "Downloading $ModelName..." -ForegroundColor Yellow
    Write-Host "  URL: $Url" -ForegroundColor Gray
    Write-Host "  Output: $outputPath" -ForegroundColor Gray
    
    try {
        # Try using Invoke-WebRequest
        $ProgressPreference = 'SilentlyContinue'
        Invoke-WebRequest -Uri $Url -OutFile $outputPath -UseBasicParsing
        
        if (Test-Path $outputPath) {
            $size = (Get-Item $outputPath).Length / 1MB
            Write-Host "✓ Downloaded successfully ($([math]::Round($size, 1)) MB)" -ForegroundColor Green
            return $true
        }
    }
    catch {
        Write-Host "✗ Download failed: $_" -ForegroundColor Red
        return $false
    }
    
    return $false
}

# Download Face Detection Model (YOLOv8n)
Write-Host "=" -NoNewline -ForegroundColor Cyan
Write-Host ("=" * 79) -ForegroundColor Cyan
Write-Host "1. FACE DETECTION MODEL" -ForegroundColor Cyan
Write-Host "=" -NoNewline -ForegroundColor Cyan
Write-Host ("=" * 79) -ForegroundColor Cyan
Write-Host ""

$faceUrl = "https://github.com/ultralytics/assets/releases/download/v8.1.0/yolov8n.pt"
$faceResult = Download-Model -Url $faceUrl -OutputFile "yolo11n_face.pt" -ModelName "Face Detection (YOLOv8n)"

if (-not $faceResult) {
    Write-Host ""
    Write-Host "Trying alternative download method..." -ForegroundColor Yellow
    
    # Try using Python ultralytics
    Write-Host "Using Python ultralytics to download..." -ForegroundColor Yellow
    python -c "from ultralytics import YOLO; import shutil; m = YOLO('yolov8n.pt'); shutil.copy(m.ckpt_path, 'models/yolo11n_face.pt'); print('✓ Downloaded via ultralytics')"
    
    if (Test-Path "models/yolo11n_face.pt") {
        $faceResult = $true
    }
}

Write-Host ""

# Download License Plate Detection Model (YOLOv8m)
Write-Host "=" -NoNewline -ForegroundColor Cyan
Write-Host ("=" * 79) -ForegroundColor Cyan
Write-Host "2. LICENSE PLATE DETECTION MODEL" -ForegroundColor Cyan
Write-Host "=" -NoNewline -ForegroundColor Cyan
Write-Host ("=" * 79) -ForegroundColor Cyan
Write-Host ""

$plateUrl = "https://github.com/ultralytics/assets/releases/download/v8.1.0/yolov8m.pt"
$plateResult = Download-Model -Url $plateUrl -OutputFile "yolo11m_plates.pt" -ModelName "Plate Detection (YOLOv8m)"

if (-not $plateResult) {
    Write-Host ""
    Write-Host "Trying alternative download method..." -ForegroundColor Yellow
    
    # Try using Python ultralytics
    Write-Host "Using Python ultralytics to download..." -ForegroundColor Yellow
    python -c "from ultralytics import YOLO; import shutil; m = YOLO('yolov8m.pt'); shutil.copy(m.ckpt_path, 'models/yolo11m_plates.pt'); print('✓ Downloaded via ultralytics')"
    
    if (Test-Path "models/yolo11m_plates.pt") {
        $plateResult = $true
    }
}

Write-Host ""

# Summary
Write-Host "=" -NoNewline -ForegroundColor Cyan
Write-Host ("=" * 79) -ForegroundColor Cyan
Write-Host "DOWNLOAD SUMMARY" -ForegroundColor Cyan
Write-Host "=" -NoNewline -ForegroundColor Cyan
Write-Host ("=" * 79) -ForegroundColor Cyan
Write-Host ""

if ($faceResult) {
    Write-Host "✓ Face detection model: SUCCESS" -ForegroundColor Green
} else {
    Write-Host "✗ Face detection model: FAILED" -ForegroundColor Red
}

if ($plateResult) {
    Write-Host "✓ Plate detection model: SUCCESS" -ForegroundColor Green
} else {
    Write-Host "✗ Plate detection model: FAILED" -ForegroundColor Red
}

Write-Host ""

if ($faceResult -and $plateResult) {
    Write-Host "✓ All models downloaded successfully!" -ForegroundColor Green
    Write-Host ""
    Write-Host "⚠ IMPORTANT NOTES:" -ForegroundColor Yellow
    Write-Host "  1. These are general YOLO models, not specifically trained for faces/plates" -ForegroundColor Yellow
    Write-Host "  2. For production, replace with properly trained models" -ForegroundColor Yellow
    Write-Host "  3. Face model: Should be trained on face detection dataset" -ForegroundColor Yellow
    Write-Host "  4. Plate model: Should be trained on license plate dataset" -ForegroundColor Yellow
    Write-Host ""
    Write-Host "Next steps:" -ForegroundColor Cyan
    Write-Host "  1. Test models: python test_pii_models.py" -ForegroundColor White
    Write-Host "  2. Train custom models for better accuracy" -ForegroundColor White
} else {
    Write-Host "✗ Some models failed to download" -ForegroundColor Red
    Write-Host ""
    Write-Host "Manual download:" -ForegroundColor Yellow
    Write-Host "  1. Download YOLOv8n: https://github.com/ultralytics/assets/releases/download/v8.1.0/yolov8n.pt" -ForegroundColor White
    Write-Host "  2. Rename to: yolo11n_face.pt" -ForegroundColor White
    Write-Host "  3. Download YOLOv8m: https://github.com/ultralytics/assets/releases/download/v8.1.0/yolov8m.pt" -ForegroundColor White
    Write-Host "  4. Rename to: yolo11m_plates.pt" -ForegroundColor White
    Write-Host "  5. Place both in: backend/models/" -ForegroundColor White
}

Write-Host ""
