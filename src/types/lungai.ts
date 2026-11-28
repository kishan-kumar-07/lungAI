export type NavSection =
  | 'home'
  | 'about'
  | 'analyze'
  | 'results'
  | 'treatment'
  | 'performance'
  | 'contact';

export type LesionCategory = 'Benign' | 'Malignant' | 'Indeterminate';

export interface CandidateLesionROI {
  x: number;
  y: number;
  radius: number;
  contrastScore: number;
  meanHuEstimate: number;
  spiculationIndex: number;
}

export interface CTPixelStats {
  channelChromaticDelta: number;
  intensityStd: number;
  meanIntensity: number;
  darkParenchymaRatio: number;
  highAttenuationRatio: number;
  candidateCentroid?: CandidateLesionROI;
}

export interface ProcessedVisuals {
  originalDataUrl: string;
  preprocessedDataUrl: string;
  binaryMaskDataUrl: string;
  segmentedOverlayRedDataUrl: string;
  segmentedOverlayGreenDataUrl: string;
  gradcamHeatmapDataUrl: string;
  gradcamOverlayDataUrl: string;
  pixelStats: CTPixelStats;
}

export interface AnalysisResult {
  id: string;
  timestamp: string;
  filename: string;
  fileSizeKB: number;
  width: number;
  height: number;
  isDicom: boolean;
  trainedWeightsLoaded: boolean;
  mode: 'TRAINED_INFERENCE' | 'DEMO_MODE';
  modelStatus: string;
  analysisStatus: 'Completed' | 'Segmentation Unavailable (Untrained Strict Mode)';
  segmentationAvailable: boolean;
  predictedCategory: LesionCategory;
  probabilities: {
    Benign: number;
    Malignant: number;
    Indeterminate: number;
  };
  preprocessing: {
    original_dimensions: string;
    model_input_resolution: string;
    pixel_normalization: string;
    noise_reduction: string;
    contrast_enhancement: string;
    hu_window_preset: string;
    chromatic_delta: number;
    intensity_std: number;
  };
  lesionMetrics: {
    detected: boolean;
    centroid_x: number;
    centroid_y: number;
    radius_px: number;
    estimated_diameter_mm: number;
    estimated_attenuation_hu: number;
    spiculation_index: number;
  };
  visuals: ProcessedVisuals;
  disclaimer: string;
}

export interface EpochRecord {
  epoch: number;
  train_loss: number;
  train_accuracy: number;
  val_loss: number;
  val_accuracy: number;
  val_dice: number;
  val_iou: number;
  val_f1: number;
}

export interface ModelPerformanceData {
  trained: boolean;
  status: string;
  message?: string;
  architecture?: string;
  dataset?: string;
  epochs_completed?: number;
  final_test_metrics?: {
    loss: number;
    accuracy: number;
    precision: number;
    recall: number;
    f1_score: number;
    roc_auc: number;
    dice_score: number;
    iou_score: number;
    confusion_matrix: number[][];
  };
  epoch_history?: EpochRecord[];
}

export interface PythonSourceFile {
  path: string;
  title: string;
  content: string;
}
