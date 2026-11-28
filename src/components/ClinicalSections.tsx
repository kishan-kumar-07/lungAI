import React, { useState } from 'react';
import {
  LesionCategory,
  ModelPerformanceData,
  PythonSourceFile,
} from '../types/lungai';
import {
  BookOpen,
  Code2,
  Copy,
  Check,
  Download,
  FileJson,
  Layers,
  ShieldAlert,
  Stethoscope,
  Terminal,
  UploadCloud,
  Send,
} from 'lucide-react';

interface AboutSectionProps {
  pythonFiles: PythonSourceFile[];
  onNavigateAnalyze: () => void;
}

export const AboutProjectSection: React.FC<AboutSectionProps> = ({
  pythonFiles,
  onNavigateAnalyze,
}) => {
  const [selectedFileIndex, setSelectedFileIndex] = useState(0);
  const [copied, setCopied] = useState(false);

  const activeFile = pythonFiles[selectedFileIndex] || {
    path: 'backend/models/architecture.py',
    title: 'Loading Python Architecture...',
    content: '# Loading source code from backend...',
  };

  const handleCopyCode = () => {
    navigator.clipboard.writeText(activeFile.content);
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  };

  const handleDownloadFile = () => {
    const blob = new Blob([activeFile.content], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = activeFile.path.split('/').pop() || 'script.py';
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-12">
      {/* Architecture Overview Header */}
      <div className="bg-white border border-slate-200 rounded-xl p-8">
        <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-6 pb-6 border-b border-slate-200">
          <div className="space-y-2 max-w-3xl">
            <div className="flex items-center gap-2 text-xs font-mono text-teal-700">
              <span>B.Tech Final-Year Academic Project</span>
              <span aria-hidden="true">·</span>
              <span>Computer-Aided Thoracic CT Diagnosis (CADe / CADx)</span>
            </div>
            <h1 className="text-2xl sm:text-3xl font-bold text-slate-900 tracking-tight">
              Lung Lesion Segmentation and Classification Using Deep Learning
            </h1>
            <p className="text-slate-600 text-base leading-relaxed">
              An integrated medical imaging pipeline combining thoracic CT Hounsfield-window preprocessing, U-Net spatial lesion segmentation, three-class CNN / Hybrid Swin Transformer classification, and Grad-CAM visual explainability.
            </p>
          </div>
          <div className="shrink-0">
            <button
              onClick={onNavigateAnalyze}
              className="px-5 py-2.5 bg-slate-900 hover:bg-slate-800 text-white text-sm font-semibold rounded-lg transition-colors whitespace-nowrap shrink-0"
            >
              Open CT Scan Analyzer
            </button>
          </div>
        </div>

        {/* Dual Architecture Comparison Grid */}
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-8 pt-8">
          <div className="space-y-4">
            <div className="text-xs font-mono text-teal-700">
              01. First Working Implementation · Lightweight Joint Baseline
            </div>
            <h2 className="text-xl font-bold text-slate-900">
              ResNet50 / EfficientNet Encoder + U-Net Decoder
            </h2>
            <p className="text-sm text-slate-600 leading-relaxed">
              Designed for reliable local execution and rapid transfer learning on standard GPU/CPU workstations. A pretrained ResNet50 backbone extracts multi-scale convolutional feature maps across four spatial stages.
            </p>
            <div className="space-y-2.5 pt-2 text-sm text-slate-700">
              <div className="flex items-start justify-between py-2 border-b border-slate-100">
                <span className="font-medium text-slate-900">Feature Extractor</span>
                <span className="font-mono text-xs text-slate-600">ResNet50 (Stages 1–4, 2048-d bottleneck)</span>
              </div>
              <div className="flex items-start justify-between py-2 border-b border-slate-100">
                <span className="font-medium text-slate-900">Segmentation Branch</span>
                <span className="font-mono text-xs text-slate-600">4-Stage U-Net Skip Decoder → 1×256×256 Sigmoid Mask</span>
              </div>
              <div className="flex items-start justify-between py-2 border-b border-slate-100">
                <span className="font-medium text-slate-900">Classification Head</span>
                <span className="font-mono text-xs text-slate-600">Mask-Guided ROI Pooling → Linear(2048→512→3) + Softmax</span>
              </div>
              <div className="flex items-start justify-between py-2">
                <span className="font-medium text-slate-900">Explainable AI Hook</span>
                <span className="font-mono text-xs text-slate-600">Grad-CAM on Final Convolutional Layer (enc4[-1])</span>
              </div>
            </div>
          </div>

          <div className="space-y-4">
            <div className="text-xs font-mono text-slate-500">
              02. Proposed Advanced Architecture · Hybrid Dual-Branch Network
            </div>
            <h2 className="text-xl font-bold text-slate-900">
              Hybrid CNN + Swin Transformer Fusion Pipeline
            </h2>
            <p className="text-sm text-slate-600 leading-relaxed">
              Addresses both fine-grained intranodular texture (spiculation, cavitation, calcification) and long-range anatomical context (pleural attachment, vascular convergence, bilateral lung symmetry).
            </p>
            <div className="space-y-2.5 pt-2 text-sm text-slate-700">
              <div className="flex items-start justify-between py-2 border-b border-slate-100">
                <span className="font-medium text-slate-900">Local Texture Branch</span>
                <span className="font-mono text-xs text-slate-600">CNN Encoder (Hounsfield density & edge gradients)</span>
              </div>
              <div className="flex items-start justify-between py-2 border-b border-slate-100">
                <span className="font-medium text-slate-900">Global Spatial Branch</span>
                <span className="font-mono text-xs text-slate-600">Swin-Tiny Shifted-Window Self-Attention (timm)</span>
              </div>
              <div className="flex items-start justify-between py-2 border-b border-slate-100">
                <span className="font-medium text-slate-900">Feature Fusion Module</span>
                <span className="font-mono text-xs text-slate-600">Cross-Branch Concatenation + LayerNorm + GELU</span>
              </div>
              <div className="flex items-start justify-between py-2">
                <span className="font-medium text-slate-900">Multi-Task Loss Function</span>
                <span className="font-mono text-xs text-slate-600">0.5·(Dice + BCE) + Class-Weighted Focal Loss (γ=2.0)</span>
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* Dataset & Preprocessing Technical Specification */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
        <div className="bg-white border border-slate-200 rounded-xl p-6 space-y-3">
          <div className="text-xs font-mono text-teal-700">Dataset Benchmark 01</div>
          <h3 className="text-lg font-bold text-slate-900">LIDC-IDRI & LUNA16</h3>
          <p className="text-sm text-slate-600 leading-relaxed">
            Trained and evaluated on publicly available thoracic CT scans from the Lung Image Database Consortium (1,018 helical thoracic CT scans) and LUNA16 (888 scans with 1,186 radiologist-verified nodules ≥ 3 mm).
          </p>
          <div className="pt-2 text-xs font-mono text-slate-500">
            Split Ratio: 70% Train · 15% Validation · 15% Test
          </div>
        </div>

        <div className="bg-white border border-slate-200 rounded-xl p-6 space-y-3">
          <div className="text-xs font-mono text-teal-700">Radiologist Consensus Labeling</div>
          <h3 className="text-lg font-bold text-slate-900">Three-Class Taxonomy</h3>
          <p className="text-sm text-slate-600 leading-relaxed">
            LIDC-IDRI nodules annotated by four thoracic radiologists on a 1–5 malignancy likelihood scale are mapped to Benign (mean &lt; 2.5), Indeterminate (2.5 to 3.5), and Malignant (mean &gt; 3.5).
          </p>
          <div className="pt-2 text-xs font-mono text-slate-500">
            Output Layer: 3-Node Softmax Probability Distribution
          </div>
        </div>

        <div className="bg-white border border-slate-200 rounded-xl p-6 space-y-3">
          <div className="text-xs font-mono text-teal-700">OpenCV & SimpleITK Pipeline</div>
          <h3 className="text-lg font-bold text-slate-900">CT Preprocessing & Guardrails</h3>
          <p className="text-sm text-slate-600 leading-relaxed">
            Clips raw Hounsfield Units to standard Lung Window (WL -600 HU, WW 1500 HU), resizes to 256×256, applies 3×3 Gaussian denoising and 8×8 CLAHE contrast enhancement, and rejects non-CT color photos.
          </p>
          <div className="pt-2 text-xs font-mono text-slate-500">
            Supports 2D Slices & Extensible 3D DICOM Volumes
          </div>
        </div>
      </div>

      {/* Live Python Codebase & Training Pipeline Inspector */}
      <div className="bg-white border border-slate-200 rounded-xl overflow-hidden">
        <div className="p-6 border-b border-slate-200 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
          <div className="space-y-1">
            <div className="flex items-center gap-2 text-xs font-mono text-teal-700">
              <Code2 className="w-4 h-4" />
              <span>Complete Python Backend & PyTorch Training Codebase</span>
            </div>
            <h2 className="text-xl font-bold text-slate-900">
              Inspect & Download Project Python Files
            </h2>
          </div>
          <div className="flex items-center gap-2 shrink-0">
            <button
              onClick={handleCopyCode}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 rounded-lg transition-colors whitespace-nowrap shrink-0"
            >
              {copied ? <Check className="w-3.5 h-3.5 text-teal-600" /> : <Copy className="w-3.5 h-3.5" />}
              <span>{copied ? 'Copied' : 'Copy Code'}</span>
            </button>
            <button
              onClick={handleDownloadFile}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-white bg-slate-900 hover:bg-slate-800 rounded-lg transition-colors whitespace-nowrap shrink-0"
            >
              <Download className="w-3.5 h-3.5" />
              <span>Download {activeFile.path.split('/').pop()}</span>
            </button>
          </div>
        </div>

        {/* File Selector Tabs */}
        <div className="px-6 py-3 bg-slate-50 border-b border-slate-200 flex items-center gap-2 overflow-x-auto">
          {pythonFiles.map((file, idx) => (
            <button
              key={file.path}
              onClick={() => setSelectedFileIndex(idx)}
              className={`px-3 py-1.5 text-xs font-mono rounded-md transition-colors whitespace-nowrap shrink-0 ${
                selectedFileIndex === idx
                  ? 'bg-slate-900 text-white font-medium'
                  : 'text-slate-600 hover:text-slate-900 hover:bg-slate-200/60'
              }`}
            >
              {file.path}
            </button>
          ))}
        </div>

        {/* Source Code Viewer */}
        <div className="p-6 bg-slate-950 text-slate-100 overflow-x-auto max-h-[520px]">
          <pre className="text-xs font-mono leading-relaxed">
            <code>{activeFile.content}</code>
          </pre>
        </div>
      </div>
    </div>
  );
};

interface TreatmentSectionProps {
  activeCategory?: LesionCategory;
}

export const TreatmentInfoSection: React.FC<TreatmentSectionProps> = ({
  activeCategory,
}) => {
  const [selectedTab, setSelectedTab] = useState<LesionCategory>(
    activeCategory || 'Malignant'
  );

  return (
    <div className="max-w-7xl mx-auto space-y-8">
      {/* Header */}
      <div className="bg-white/90 backdrop-blur-xs border border-slate-200 rounded-xl p-8 space-y-6">
        <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-4">
          <div className="space-y-1">
            <h1 className="text-2xl sm:text-3xl font-bold text-slate-900 tracking-tight">
              Educational Medical Management & Treatment Information
            </h1>
          </div>

          {/* Interactive Category Filter Control */}
          <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-lg self-start">
            {(['Benign', 'Malignant', 'Indeterminate'] as LesionCategory[]).map((cat) => (
              <button
                key={cat}
                onClick={() => setSelectedTab(cat)}
                className={`px-3.5 py-2 text-xs font-semibold rounded-md transition-colors whitespace-nowrap shrink-0 ${
                  selectedTab === cat
                    ? 'bg-white text-slate-900 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                {cat}
                {activeCategory === cat ? ' (Current Scan)' : ''}
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* Three Educational Cards (Highlighting Selected Category) */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* A. BENIGN */}
        <div
          className={`bg-white/90 backdrop-blur-xs rounded-xl p-7 transition-all border ${
            selectedTab === 'Benign'
              ? 'border-teal-600 ring-2 ring-teal-600/15'
              : 'border-slate-200'
          }`}
        >
          <div className="flex items-center justify-between pb-4 border-b border-slate-100">
            <div>
              <div className="text-xs font-mono text-teal-700">Category A · Low Risk</div>
              <h2 className="text-xl font-bold text-slate-900 mt-0.5">Benign Lesions</h2>
            </div>
            <Stethoscope className="w-5 h-5 text-teal-700" />
          </div>

          <div className="mt-5 space-y-4 text-sm text-slate-600 leading-relaxed">
            <p>
              <strong className="text-slate-900">Non-Cancerous Etiology:</strong> Benign lung nodules are non-cancerous localized growths. Common causes include healed infectious granulomas (histoplasmosis or mycobacterial infection), pulmonary hamartomas, or focal scar tissue.
            </p>
            <div className="space-y-2 pt-1">
              <div className="text-xs font-semibold text-slate-900">
                Typical Clinical Management & Follow-Up:
              </div>
              <ul className="space-y-2 text-slate-600 list-disc pl-4">
                <li>
                  <strong>Periodic CT Monitoring:</strong> Management frequently involves serial low-dose CT surveillance (e.g., at 6 to 12 months) to confirm two-year volumetric stability.
                </li>
                <li>
                  <strong>Clinical History Correlation:</strong> Additional investigation may be required depending on imaging characteristics, patient age, smoking history, or occupational exposure.
                </li>
                <li>
                  <strong>Conservative Approach:</strong> Invasive treatment or surgical resection is generally not necessary for confirmed stable benign nodules.
                </li>
                <li>
                  <strong>Physician Oversight:</strong> A qualified physician or pulmonologist must determine the appropriate follow-up schedule.
                </li>
              </ul>
            </div>
          </div>
        </div>

        {/* B. MALIGNANT */}
        <div
          className={`bg-white/90 backdrop-blur-xs rounded-xl p-7 transition-all border ${
            selectedTab === 'Malignant'
              ? 'border-rose-600 ring-2 ring-rose-600/15'
              : 'border-slate-200'
          }`}
        >
          <div className="flex items-center justify-between pb-4 border-b border-slate-100">
            <div>
              <div className="text-xs font-mono text-rose-700">Category B · High Suspicion</div>
              <h2 className="text-xl font-bold text-slate-900 mt-0.5">Malignant Lesions</h2>
            </div>
            <Stethoscope className="w-5 h-5 text-rose-700" />
          </div>

          <div className="mt-5 space-y-4 text-sm text-slate-600 leading-relaxed">
            <p>
              <strong className="text-slate-900">Specialist Assessment Required:</strong> Malignant lesions may indicate primary lung cancer (such as Non-Small Cell Lung Carcinoma or Small Cell Lung Carcinoma) or pulmonary metastasis and require prompt multidisciplinary evaluation.
            </p>
            <div className="space-y-2 pt-1">
              <div className="text-xs font-semibold text-slate-900">
                Diagnostic Confirmation & Potential Modalities:
              </div>
              <ul className="space-y-2 text-slate-600 list-disc pl-4">
                <li>
                  <strong>Mandatory Diagnostic Workup:</strong> Tissue biopsy (CT-guided transthoracic needle biopsy or bronchoscopy) and staging (PET-CT / brain MRI) are required to establish a definitive diagnosis.
                </li>
                <li>
                  <strong>Possible Treatment Approaches:</strong>
                  <div className="mt-1 text-xs font-mono text-slate-700">
                    Surgery (Lobectomy / Segmentectomy) · Radiation Therapy (SBRT) · Systemic Chemotherapy · Molecular Targeted Therapy · Immunotherapy
                  </div>
                </li>
                <li>
                  <strong>Individualized Factors:</strong> Actual treatment depends on confirmed histopathology, cancer subtype, TNM stage, molecular biomarkers (EGFR, ALK, ROS1, PD-L1), and overall patient pulmonary function.
                </li>
                <li>
                  <strong>Recommended Specialists:</strong> Consult a board-certified <strong>pulmonologist</strong> and <strong>medical/thoracic oncologist</strong>.
                </li>
              </ul>
            </div>
          </div>
        </div>

        {/* C. INDETERMINATE */}
        <div
          className={`bg-white/90 backdrop-blur-xs rounded-xl p-7 transition-all border ${
            selectedTab === 'Indeterminate'
              ? 'border-amber-600 ring-2 ring-amber-600/15'
              : 'border-slate-200'
          }`}
        >
          <div className="flex items-center justify-between pb-4 border-b border-slate-100">
            <div>
              <div className="text-xs font-mono text-amber-700">Category C · Equivocal Morphology</div>
              <h2 className="text-xl font-bold text-slate-900 mt-0.5">Indeterminate Lesions</h2>
            </div>
            <Stethoscope className="w-5 h-5 text-amber-700" />
          </div>

          <div className="mt-5 space-y-4 text-sm text-slate-600 leading-relaxed">
            <p>
              <strong className="text-slate-900">Diagnostic Uncertainty:</strong> An indeterminate classification means the lesion exhibits overlapping morphological characteristics (such as subsolid ground-glass opacity or intermediate 6–10 mm diameter) that cannot be confidently categorized from a single CT slice.
            </p>
            <div className="space-y-2 pt-1">
              <div className="text-xs font-semibold text-slate-900">
                Recommended Clinical Evaluation Steps:
              </div>
              <ul className="space-y-2 text-slate-600 list-disc pl-4">
                <li>
                  <strong>Expert Radiologist Review:</strong> Comprehensive review by a subspecialty thoracic radiologist comparing current thin-section CT slices with any prior imaging studies.
                </li>
                <li>
                  <strong>Follow-Up CT Scans:</strong> Interval follow-up high-resolution CT (e.g., at 3 to 6 months) to assess volume doubling time or solid component progression.
                </li>
                <li>
                  <strong>Further Diagnostic Tests:</strong> Depending on clinical pretest probability (Brock or Mayo Clinic risk models), the treating doctor may recommend FDG PET-CT imaging or non-surgical biopsy.
                </li>
              </ul>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};

interface PerformanceSectionProps {
  performanceData: ModelPerformanceData | null;
  onUploadHistoryJson: (data: ModelPerformanceData) => void;
}

export const ModelPerformanceSection: React.FC<PerformanceSectionProps> = ({
  performanceData,
  onUploadHistoryJson,
}) => {
  const [uploadError, setUploadError] = useState<string | null>(null);

  const handleFileUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    setUploadError(null);
    const file = e.target.files?.[0];
    if (!file) return;

    const reader = new FileReader();
    reader.onload = (event) => {
      try {
        const parsed = JSON.parse(String(event.target?.result));
        if (!parsed.final_test_metrics || !Array.isArray(parsed.epoch_history)) {
          setUploadError(
            'Invalid training_history.json format. Expected "final_test_metrics" and "epoch_history" keys generated by backend/training/train.py.'
          );
          return;
        }
        onUploadHistoryJson({
          ...parsed,
          trained: true,
          status: 'Loaded from Uploaded training_history.json',
        });
      } catch {
        setUploadError('Could not parse JSON file. Please upload a valid training_history.json.');
      }
    };
    reader.readAsText(file);
  };

  const isTrained = Boolean(performanceData?.trained && performanceData?.final_test_metrics);
  const metrics = performanceData?.final_test_metrics;
  const history = performanceData?.epoch_history || [];
  const lastEpoch = history.length > 0 ? history[history.length - 1] : null;

  return (
    <div className="space-y-8">
      {/* Header Banner */}
      <div className="bg-white border border-slate-200 rounded-xl p-8">
        <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-6">
          <div className="space-y-2 max-w-3xl">
            <div className="flex items-center gap-2 text-xs font-mono text-teal-700">
              <span>Empirical Evaluation Dashboard</span>
              <span aria-hidden="true">·</span>
              <span>Zero Fabricated Metrics Policy</span>
            </div>
            <h1 className="text-2xl sm:text-3xl font-bold text-slate-900 tracking-tight">
              Model Performance & Validation Metrics
            </h1>
            <p className="text-sm text-slate-600 leading-relaxed">
              Displays actual measured training and test-set evaluation metrics generated by <code className="font-mono text-xs bg-slate-100 px-1.5 py-0.5 rounded">backend/training/train.py</code>. When training has not yet been performed, all metric cards explicitly report <strong>Model not trained yet</strong> rather than fabricated values.
            </p>
          </div>

          {/* Upload actual training_history.json button */}
          <div className="shrink-0">
            <label className="inline-flex items-center gap-2 px-4 py-2.5 bg-slate-900 hover:bg-slate-800 text-white text-xs font-semibold rounded-lg cursor-pointer transition-colors whitespace-nowrap shrink-0">
              <FileJson className="w-4 h-4" />
              <span>Import training_history.json</span>
              <input
                type="file"
                accept=".json"
                onChange={handleFileUpload}
                className="hidden"
              />
            </label>
          </div>
        </div>

        {uploadError && (
          <div className="mt-4 p-4 bg-rose-50 border border-rose-200 rounded-lg text-xs text-rose-800 font-medium">
            {uploadError}
          </div>
        )}
      </div>

      {/* Untrained State Notice Banner */}
      {!isTrained && (
        <div className="bg-white border border-slate-200 rounded-xl p-8 space-y-6">
          <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 pb-6 border-b border-slate-200">
            <div className="space-y-1">
              <div className="text-xs font-mono text-amber-700">
                Checkpoint Status · backend/checkpoints/training_history.json Not Found
              </div>
              <h2 className="text-2xl font-bold text-slate-900">
                Model not trained yet
              </h2>
              <p className="text-sm text-slate-600">
                {performanceData?.message ||
                  'No trained checkpoint or training_history.json exists yet. Follow the commands below to train the model on LIDC-IDRI / LUNA16 and populate real empirical metrics.'}
              </p>
            </div>
          </div>

          {/* All 11 Required Metrics Explicitly Showing "Model not trained yet" */}
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
            {[
              'Training Accuracy',
              'Validation Accuracy',
              'Training Loss',
              'Validation Loss',
              'Macro Precision',
              'Macro Recall (Sensitivity)',
              'Macro F1-Score',
              'Multi-Class ROC-AUC',
              'Segmentation Dice Score',
              'Intersection over Union (IoU)',
              '3×3 Confusion Matrix',
              'Best Checkpoint Epoch',
            ].map((metricName) => (
              <div
                key={metricName}
                className="p-4 bg-slate-50 border border-slate-200 rounded-lg space-y-1.5"
              >
                <div className="text-xs font-medium text-slate-500">{metricName}</div>
                <div className="text-sm font-mono font-semibold text-slate-700 tabular-nums">
                  Model not trained yet
                </div>
              </div>
            ))}
          </div>

          {/* Instructions to Train Model */}
          <div className="pt-4 space-y-3">
            <div className="flex items-center gap-2 text-xs font-mono text-slate-700">
              <Terminal className="w-4 h-4 text-teal-700" />
              <span>How to Generate Actual Measured Training & Test Metrics</span>
            </div>
            <div className="p-4 bg-slate-950 text-slate-200 rounded-lg font-mono text-xs space-y-1.5 overflow-x-auto">
              <div># 1. Prepare LUNA16 / LIDC-IDRI axial slices and consensus masks (70/15/15 split)</div>
              <div className="text-teal-400">
                python -m backend.training.prepare_dataset --raw_dir ./data/raw_luna16 --annotations_csv ./data/raw_luna16/annotations.csv --output_dir ./data/processed_lungai
              </div>
              <div className="pt-2"># 2. Train ResNet50 + U-Net (or --arch hybrid_swin) with Dice+BCE & Class-Weighted Focal Loss</div>
              <div className="text-teal-400">
                python -m backend.training.train --data_dir ./data/processed_lungai --epochs 35 --batch_size 16 --arch resnet_unet
              </div>
              <div className="pt-2"># 3. Automatically writes backend/checkpoints/lungai_hybrid_best.pth and backend/checkpoints/training_history.json</div>
            </div>
          </div>
        </div>
      )}

      {/* Populated State (When actual training_history.json is present on disk or imported) */}
      {isTrained && metrics && (
        <div className="space-y-8">
          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-4">
            {[
              {
                label: 'Training Accuracy',
                val: lastEpoch ? `${(lastEpoch.train_accuracy * 100).toFixed(2)}%` : 'N/A',
              },
              {
                label: 'Validation Accuracy',
                val: lastEpoch ? `${(lastEpoch.val_accuracy * 100).toFixed(2)}%` : `${(metrics.accuracy * 100).toFixed(2)}%`,
              },
              {
                label: 'Training Loss',
                val: lastEpoch ? lastEpoch.train_loss.toFixed(4) : 'N/A',
              },
              {
                label: 'Validation Loss',
                val: lastEpoch ? lastEpoch.val_loss.toFixed(4) : metrics.loss.toFixed(4),
              },
              {
                label: 'Precision (Macro)',
                val: `${(metrics.precision * 100).toFixed(2)}%`,
              },
              {
                label: 'Recall / Sensitivity',
                val: `${(metrics.recall * 100).toFixed(2)}%`,
              },
              {
                label: 'F1-Score',
                val: `${(metrics.f1_score * 100).toFixed(2)}%`,
              },
              {
                label: 'ROC-AUC (OvR)',
                val: metrics.roc_auc.toFixed(4),
              },
              {
                label: 'Segmentation Dice',
                val: `${(metrics.dice_score * 100).toFixed(2)}%`,
              },
              {
                label: 'Segmentation IoU',
                val: `${(metrics.iou_score * 100).toFixed(2)}%`,
              },
            ].map((item) => (
              <div
                key={item.label}
                className="bg-white border border-slate-200 rounded-xl p-5 space-y-1"
              >
                <div className="text-xs text-slate-500">{item.label}</div>
                <div className="text-2xl font-mono font-bold text-slate-900 tabular-nums">
                  {item.val}
                </div>
              </div>
            ))}
          </div>

          {/* Training Curves & Confusion Matrix */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            {/* Epoch History Table */}
            <div className="bg-white border border-slate-200 rounded-xl p-6 space-y-4">
              <h3 className="text-lg font-bold text-slate-900">
                Measured Epoch Training History
              </h3>
              <div className="overflow-x-auto max-h-72">
                <table className="w-full text-left border-collapse text-xs font-mono tabular-nums">
                  <thead>
                    <tr className="border-b border-slate-200 text-slate-500">
                      <th className="py-2 pr-3">Epoch</th>
                      <th className="py-2 pr-3">Train Acc</th>
                      <th className="py-2 pr-3">Val Acc</th>
                      <th className="py-2 pr-3">Train Loss</th>
                      <th className="py-2 pr-3">Val Loss</th>
                      <th className="py-2">Val Dice</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {history.map((h) => (
                      <tr key={h.epoch} className="hover:bg-slate-50">
                        <td className="py-2 pr-3 font-semibold">{h.epoch}</td>
                        <td className="py-2 pr-3">{(h.train_accuracy * 100).toFixed(1)}%</td>
                        <td className="py-2 pr-3 text-teal-700 font-semibold">
                          {(h.val_accuracy * 100).toFixed(1)}%
                        </td>
                        <td className="py-2 pr-3">{h.train_loss.toFixed(4)}</td>
                        <td className="py-2 pr-3">{h.val_loss.toFixed(4)}</td>
                        <td className="py-2">{(h.val_dice * 100).toFixed(1)}%</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            {/* 3x3 Confusion Matrix */}
            <div className="bg-white border border-slate-200 rounded-xl p-6 space-y-4">
              <h3 className="text-lg font-bold text-slate-900">
                Test-Set 3×3 Confusion Matrix
              </h3>
              <div className="grid grid-cols-4 gap-2 text-xs font-mono tabular-nums pt-2">
                <div className="p-3 text-slate-400">Actual \ Pred</div>
                <div className="p-3 font-bold text-slate-700 text-center">Benign</div>
                <div className="p-3 font-bold text-slate-700 text-center">Malignant</div>
                <div className="p-3 font-bold text-slate-700 text-center">Indeterm.</div>

                {(['Benign', 'Malignant', 'Indeterminate'] as const).map((rowLabel, rIdx) => (
                  <React.Fragment key={rowLabel}>
                    <div className="p-3 font-bold text-slate-700 flex items-center">
                      {rowLabel}
                    </div>
                    {[0, 1, 2].map((cIdx) => {
                      const count = metrics.confusion_matrix?.[rIdx]?.[cIdx] ?? 0;
                      const isDiag = rIdx === cIdx;
                      return (
                        <div
                          key={cIdx}
                          className={`p-4 rounded-lg text-center text-base font-bold ${
                            isDiag
                              ? 'bg-teal-600 text-white'
                              : 'bg-slate-100 text-slate-700'
                          }`}
                        >
                          {count}
                        </div>
                      );
                    })}
                  </React.Fragment>
                ))}
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};

export const ContactSection: React.FC = () => {
  const [name, setName] = useState('');
  const [email, setEmail] = useState('');
  const [institution, setInstitution] = useState('');
  const [message, setMessage] = useState('');
  const [submitted, setSubmitted] = useState(false);

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (!name.trim() || !email.trim() || !message.trim()) return;
    setSubmitted(true);
  };

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-8">
      {/* Left Column: Academic Project & Documentation Details */}
      <div className="lg:col-span-5 bg-white border border-slate-200 rounded-xl p-8 space-y-6">
        <div className="space-y-2">
          <div className="text-xs font-mono text-teal-700">
            Academic Research Contact & Documentation
          </div>
          <h1 className="text-2xl font-bold text-slate-900">
            Final-Year B.Tech Engineering Project
          </h1>
          <p className="text-sm text-slate-600 leading-relaxed">
            Developed as a demonstration of deep learning in thoracic radiology: combining CNN local feature extraction, U-Net spatial segmentation, Swin Transformer global context modeling, and Grad-CAM visual attention.
          </p>
        </div>

        <div className="space-y-4 pt-2 border-t border-slate-200 text-sm">
          <div>
            <div className="text-xs font-mono text-slate-400">PROJECT TITLE</div>
            <div className="font-semibold text-slate-900 mt-0.5">
              Lung Lesion Segmentation and Classification Using Deep Learning
            </div>
          </div>
          <div>
            <div className="text-xs font-mono text-slate-400">PUBLIC BENCHMARK DATASETS</div>
            <div className="font-medium text-slate-800 mt-0.5">
              LIDC-IDRI (The Cancer Imaging Archive) · LUNA16 (Grand Challenge)
            </div>
          </div>
          <div>
            <div className="text-xs font-mono text-slate-400">CORE OPEN-SOURCE STACK</div>
            <div className="font-mono text-xs text-slate-700 mt-0.5">
              React · Tailwind CSS · Python FastAPI · PyTorch · OpenCV · SimpleITK · Grad-CAM
            </div>
          </div>
          <div>
            <div className="text-xs font-mono text-slate-400">BACKEND REST ENDPOINTS</div>
            <div className="font-mono text-xs text-slate-700 mt-1 space-y-1">
              <div>POST /upload · Validate & preprocess CT slice</div>
              <div>POST /segment · U-Net lesion segmentation</div>
              <div>POST /predict · 3-class CNN classification</div>
              <div>POST /gradcam · Grad-CAM attention heatmap</div>
              <div>GET /model-performance · Empirical metrics</div>
              <div>GET /health · Checkpoint & system health</div>
            </div>
          </div>
        </div>
      </div>

      {/* Right Column: Academic Evaluator Feedback & Inquiry Form */}
      <div className="lg:col-span-7 bg-white border border-slate-200 rounded-xl p-8">
        <h2 className="text-xl font-bold text-slate-900">
          Academic Review & Research Inquiry Form
        </h2>
        <p className="text-sm text-slate-600 mt-1">
          Submit questions regarding dataset preprocessing, model checkpoints, or clinical evaluation methodology.
        </p>

        {submitted ? (
          <div className="mt-6 p-6 bg-teal-50 border border-teal-200 rounded-xl space-y-3">
            <div className="text-base font-bold text-teal-950">
              Inquiry Recorded for Project Evaluation
            </div>
            <p className="text-sm text-teal-900">
              Thank you, <strong>{name}</strong> ({institution || 'Academic Reviewer'}). Your message has been logged in the local project demonstration session.
            </p>
            <button
              onClick={() => {
                setSubmitted(false);
                setName('');
                setEmail('');
                setInstitution('');
                setMessage('');
              }}
              className="px-4 py-2 bg-slate-900 text-white text-xs font-semibold rounded-lg hover:bg-slate-800 transition-colors"
            >
              Send Another Inquiry
            </button>
          </div>
        ) : (
          <form onSubmit={handleSubmit} className="mt-6 space-y-4">
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
              <div>
                <label className="block text-xs font-semibold text-slate-700 mb-1.5">
                  Reviewer / Researcher Name *
                </label>
                <input
                  type="text"
                  required
                  value={name}
                  onChange={(e) => setName(e.target.value)}
                  placeholder="Dr. A. Sharma / Prof. R. Verma"
                  className="w-full px-3.5 py-2.5 text-sm bg-slate-50 border border-slate-300 rounded-lg focus:outline-none focus:border-teal-600"
                />
              </div>
              <div>
                <label className="block text-xs font-semibold text-slate-700 mb-1.5">
                  Academic / Institutional Email *
                </label>
                <input
                  type="email"
                  required
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                  placeholder="reviewer@university.edu"
                  className="w-full px-3.5 py-2.5 text-sm bg-slate-50 border border-slate-300 rounded-lg focus:outline-none focus:border-teal-600"
                />
              </div>
            </div>

            <div>
              <label className="block text-xs font-semibold text-slate-700 mb-1.5">
                Department / Institution
              </label>
              <input
                type="text"
                value={institution}
                onChange={(e) => setInstitution(e.target.value)}
                placeholder="Department of Computer Science & Engineering / Radiology"
                className="w-full px-3.5 py-2.5 text-sm bg-slate-50 border border-slate-300 rounded-lg focus:outline-none focus:border-teal-600"
              />
            </div>

            <div>
              <label className="block text-xs font-semibold text-slate-700 mb-1.5">
                Research Feedback or Technical Question *
              </label>
              <textarea
                rows={4}
                required
                value={message}
                onChange={(e) => setMessage(e.target.value)}
                placeholder="Enter comments regarding U-Net Dice loss weighting, LIDC-IDRI consensus masks, or Grad-CAM visualization..."
                className="w-full px-3.5 py-2.5 text-sm bg-slate-50 border border-slate-300 rounded-lg focus:outline-none focus:border-teal-600"
              />
            </div>

            <button
              type="submit"
              className="inline-flex items-center gap-2 px-5 py-2.5 bg-slate-900 hover:bg-slate-800 text-white text-sm font-semibold rounded-lg transition-colors"
            >
              <Send className="w-4 h-4" />
              <span>Submit Academic Inquiry</span>
            </button>
          </form>
        )}
      </div>
    </div>
  );
};
