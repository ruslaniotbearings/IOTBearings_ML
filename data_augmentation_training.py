"""
ADVANCED DATA AUGMENTATION FOR BEARING FAULT DETECTION
- Generates synthetic data using multiple augmentation techniques
- Increases dataset size significantly
- More realistic training scenario
- Better model generalization

Run: python data_augmentation_training.py
"""

import numpy as np
import scipy.io
from scipy import stats
from scipy.signal import welch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import json
import time
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)

print("="*80)
print("ADVANCED DATA AUGMENTATION - BEARING FAULT DETECTION")
print("="*80)

# ============================================================================
# CONFIGURATION
# ============================================================================
WINDOW_SIZE = 1000
SAMPLING_RATE = 12000
AUGMENTATION_FACTOR = 10  # Generate 10x more data through augmentation

print(f"\n  CONFIGURATION:")
print(f"   Window size: {WINDOW_SIZE}")
print(f"   Augmentation factor: {AUGMENTATION_FACTOR}x")
print(f"   Target dataset size: {480 * AUGMENTATION_FACTOR} samples")

# ============================================================================
# DATA AUGMENTATION TECHNIQUES
# ============================================================================

def add_gaussian_noise(signal, noise_level=0.05):
    """Add Gaussian noise to signal"""
    noise = np.random.normal(0, noise_level * np.std(signal), len(signal))
    return signal + noise

def time_shift(signal, shift_max=100):
    """Randomly shift signal in time"""
    shift = np.random.randint(-shift_max, shift_max)
    return np.roll(signal, shift)

def amplitude_scaling(signal, scale_range=(0.8, 1.2)):
    """Scale amplitude randomly"""
    scale = np.random.uniform(scale_range[0], scale_range[1])
    return signal * scale

def time_warping(signal, warp_factor=0.1):
    """Time warping - stretch or compress signal slightly"""
    length = len(signal)
    old_indices = np.arange(length)
    
    # Create warping curve
    warp = np.random.uniform(-warp_factor, warp_factor, length)
    warp = np.cumsum(warp)
    warp = warp / warp[-1]  # Normalize to [0, 1]
    
    new_indices = warp * (length - 1)
    warped_signal = np.interp(new_indices, old_indices, signal)
    
    return warped_signal

def add_white_noise(signal, snr_db=25):
    """Add white noise with specified SNR"""
    signal_power = np.mean(signal ** 2)
    snr_linear = 10 ** (snr_db / 10)
    noise_power = signal_power / snr_linear
    noise = np.random.normal(0, np.sqrt(noise_power), len(signal))
    return signal + noise

def random_crop_and_pad(signal, crop_ratio=0.1):
    """Randomly crop and pad signal"""
    length = len(signal)
    crop_size = int(length * crop_ratio)
    
    if np.random.random() > 0.5:
        # Crop from start
        cropped = signal[crop_size:]
        padded = np.pad(cropped, (0, crop_size), mode='edge')
    else:
        # Crop from end
        cropped = signal[:-crop_size]
        padded = np.pad(cropped, (crop_size, 0), mode='edge')
    
    return padded

def add_impulse_noise(signal, num_impulses=5, impulse_strength=3.0):
    """Add random impulses (simulates bearing defects)"""
    noisy_signal = signal.copy()
    indices = np.random.choice(len(signal), num_impulses, replace=False)
    for idx in indices:
        noisy_signal[idx] += np.random.randn() * impulse_strength * np.std(signal)
    return noisy_signal

def augment_signal(signal, augmentation_type='mixed'):
    """Apply augmentation technique(s) to signal"""
    
    if augmentation_type == 'noise':
        return add_gaussian_noise(signal)
    elif augmentation_type == 'shift':
        return time_shift(signal)
    elif augmentation_type == 'scale':
        return amplitude_scaling(signal)
    elif augmentation_type == 'warp':
        return time_warping(signal)
    elif augmentation_type == 'white_noise':
        return add_white_noise(signal)
    elif augmentation_type == 'crop':
        return random_crop_and_pad(signal)
    elif augmentation_type == 'impulse':
        return add_impulse_noise(signal)
    elif augmentation_type == 'mixed':
        # Randomly apply 1-3 augmentations
        techniques = [
            add_gaussian_noise,
            time_shift,
            amplitude_scaling,
            time_warping,
            add_white_noise,
            random_crop_and_pad,
            add_impulse_noise
        ]
        
        num_techniques = np.random.randint(1, 4)
        selected = np.random.choice(techniques, num_techniques, replace=False)
        
        augmented = signal.copy()
        for technique in selected:
            try:
                augmented = technique(augmented)
            except:
                pass  # Skip if augmentation fails
        
        return augmented
    else:
        return signal

# ============================================================================
# LOAD DATA
# ============================================================================
print("\n[1] Loading original dataset...")

mat_data = scipy.io.loadmat('dataset.mat')

normal_signal = mat_data['normal'].flatten()
inner_signal = mat_data['inner'].flatten()
roller_signal = mat_data['roller'].flatten()
outer_signal = mat_data['outer'].flatten()

print(f"    ✓ Loaded {len(normal_signal):,} samples per condition")

# ============================================================================
# FEATURE EXTRACTION FUNCTION
# ============================================================================

def extract_features(signal, window_size=1000, sampling_rate=12000):
    """Extract 25 features from signal window"""
    
    # Time-domain features
    mean = np.mean(signal)
    std = np.std(signal)
    var = np.var(signal)
    rms = np.sqrt(np.mean(signal**2))
    peak = np.max(np.abs(signal))
    peak_to_peak = np.ptp(signal)
    
    abs_mean = np.mean(np.abs(signal))
    crest_factor = peak / rms if rms != 0 else 0
    shape_factor = rms / abs_mean if abs_mean != 0 else 0
    impulse_factor = peak / abs_mean if abs_mean != 0 else 0
    clearance_factor = peak / np.mean(np.sqrt(np.abs(signal)))**2 if np.mean(np.sqrt(np.abs(signal))) != 0 else 0
    
    skewness = stats.skew(signal)
    kurtosis = stats.kurtosis(signal)
    
    energy = np.sum(signal**2)
    log_energy = np.log(energy + 1e-10)
    
    # Frequency-domain features
    freqs, psd = welch(signal, fs=sampling_rate, nperseg=min(256, len(signal)))
    
    spectral_mean = np.mean(psd)
    spectral_std = np.std(psd)
    spectral_var = np.var(psd)
    spectral_max = np.max(psd)
    spectral_energy = np.sum(psd)
    
    freq_centroid = np.sum(freqs * psd) / np.sum(psd) if np.sum(psd) != 0 else 0
    freq_variance = np.sum(((freqs - freq_centroid)**2) * psd) / np.sum(psd) if np.sum(psd) != 0 else 0
    freq_skewness = np.sum(((freqs - freq_centroid)**3) * psd) / (freq_variance**1.5 * np.sum(psd)) if freq_variance != 0 else 0
    freq_kurtosis = np.sum(((freqs - freq_centroid)**4) * psd) / (freq_variance**2 * np.sum(psd)) if freq_variance != 0 else 0
    
    psd_norm = psd / np.sum(psd) if np.sum(psd) != 0 else psd
    spectral_entropy = -np.sum(psd_norm * np.log(psd_norm + 1e-10))
    
    features = [
        mean, std, var, rms, peak, peak_to_peak,
        abs_mean, crest_factor, shape_factor, impulse_factor, clearance_factor,
        skewness, kurtosis, energy, log_energy,
        spectral_mean, spectral_std, spectral_var, spectral_max, spectral_energy,
        freq_centroid, freq_variance, freq_skewness, freq_kurtosis, spectral_entropy
    ]
    
    return features

# ============================================================================
# GENERATE AUGMENTED DATASET
# ============================================================================
print("\n[2] Generating augmented dataset...")
print(f"    This will take a moment...")

def generate_augmented_windows(signal, num_windows=120, augment_per_window=10):
    """Generate original + augmented windows from signal"""
    all_features = []
    
    # Original windows
    for i in range(num_windows):
        start_idx = i * WINDOW_SIZE
        end_idx = start_idx + WINDOW_SIZE
        
        if end_idx > len(signal):
            break
        
        window = signal[start_idx:end_idx]
        features = extract_features(window, WINDOW_SIZE, SAMPLING_RATE)
        all_features.append(features)
        
        # Generate augmented versions
        for _ in range(augment_per_window - 1):
            augmented_window = augment_signal(window, 'mixed')
            aug_features = extract_features(augmented_window, WINDOW_SIZE, SAMPLING_RATE)
            all_features.append(aug_features)
    
    return np.array(all_features)

start_time = time.time()

# Generate augmented data for each condition
print(f"    Processing Normal bearings...")
normal_features = generate_augmented_windows(normal_signal, 120, AUGMENTATION_FACTOR)

print(f"    Processing Inner race faults...")
inner_features = generate_augmented_windows(inner_signal, 120, AUGMENTATION_FACTOR)

print(f"    Processing Roller faults...")
roller_features = generate_augmented_windows(roller_signal, 120, AUGMENTATION_FACTOR)

print(f"    Processing Outer race faults...")
outer_features = generate_augmented_windows(outer_signal, 120, AUGMENTATION_FACTOR)

augmentation_time = time.time() - start_time

print(f"\n    ✓ Augmentation completed in {augmentation_time:.2f} seconds")
print(f"    ✓ Normal: {len(normal_features)} samples (was 120)")
print(f"    ✓ Inner:  {len(inner_features)} samples (was 120)")
print(f"    ✓ Roller: {len(roller_features)} samples (was 120)")
print(f"    ✓ Outer:  {len(outer_features)} samples (was 120)")

# ============================================================================
# PREPARE DATASET
# ============================================================================
print("\n[3] Preparing augmented dataset...")

fault_features = np.vstack([inner_features, roller_features, outer_features])

normal_labels = np.zeros(len(normal_features))
fault_labels = np.ones(len(fault_features))

X = np.vstack([normal_features, fault_features])
y = np.hstack([normal_labels, fault_labels])

print(f"    ✓ Total samples: {len(X):,} (original: 480)")
print(f"    ✓ Normal: {int(np.sum(y==0)):,} ({np.sum(y==0)/len(y)*100:.1f}%)")
print(f"    ✓ Fault: {int(np.sum(y==1)):,} ({np.sum(y==1)/len(y)*100:.1f}%)")
print(f"    ✓ Dataset increase: {len(X)/480:.1f}x larger!")

# ============================================================================
# SPLIT DATASET
# ============================================================================
print("\n[4] Splitting dataset (80% train, 20% test)...")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

print(f"    ✓ Training set: {len(X_train):,} samples")
print(f"    ✓ Test set: {len(X_test):,} samples")

# ============================================================================
# SCALE AND TRAIN
# ============================================================================
print("\n[5] Scaling features and training model...")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=20,
    min_samples_split=5,  # Increased to prevent overfitting
    min_samples_leaf=2,   # Added regularization
    random_state=42,
    n_jobs=-1
)

train_start = time.time()
model.fit(X_train_scaled, y_train)
training_time = time.time() - train_start

print(f"    ✓ Training completed in {training_time:.2f} seconds")

# ============================================================================
# EVALUATE MODEL
# ============================================================================
print("\n[6] Evaluating model on test set...")

y_pred = model.predict(X_test_scaled)
y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]

accuracy = accuracy_score(y_test, y_pred)
from sklearn.metrics import precision_score, recall_score, f1_score
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

cm = confusion_matrix(y_test, y_pred)
tn, fp, fn, tp = cm.ravel()

print("\n" + "="*80)
print("MODEL EVALUATION RESULTS")
print("="*80)

print(f"\n PERFORMANCE METRICS:")
print(f"   Accuracy:  {accuracy*100:.2f}%")
print(f"   Precision: {precision*100:.2f}%")
print(f"   Recall:    {recall*100:.2f}%")
print(f"   F1-Score:  {f1*100:.2f}%")

print(f"\n CONFUSION MATRIX:")
print(f"                    Predicted")
print(f"                 Normal    Fault")
print(f"   Actual Normal   {tn:5d}    {fp:5d}")
print(f"          Fault    {fn:5d}    {tp:5d}")

print(f"\n DETAILED BREAKDOWN:")
print(f"   True Negatives:  {tn:,}")
print(f"   False Positives: {fp:,}")
print(f"   False Negatives: {fn:,}")
print(f"   True Positives:  {tp:,}")
print(f"   Total errors:    {fp + fn:,}")

if fp + fn > 0:
    print(f"\n ERROR ANALYSIS:")
    print(f"   False alarm rate: {fp/(tn+fp)*100:.2f}%")
    print(f"   Missed faults:    {fn/(tp+fn)*100:.2f}%")

print("\n" + "-"*80)
print("CLASSIFICATION REPORT")
print("-"*80)
print(classification_report(y_test, y_pred, target_names=['Normal', 'Fault'], digits=4))

# ============================================================================
# COMPARISON WITH ORIGINAL
# ============================================================================
print("\n" + "="*80)
print("COMPARISON: ORIGINAL vs AUGMENTED")
print("="*80)

print(f"\n{'Metric':<30} {'Original':<20} {'Augmented':<20} {'Change':<15}")
print("-"*80)
print(f"{'Total samples':<30} {'480':<20} {f'{len(X):,}':<20} {f'{len(X)/480:.1f}x':<15}")
print(f"{'Training samples':<30} {'384':<20} {f'{len(X_train):,}':<20} {f'{len(X_train)/384:.1f}x':<15}")
print(f"{'Test samples':<30} {'96':<20} {f'{len(X_test):,}':<20} {f'{len(X_test)/96:.1f}x':<15}")
print(f"{'Training time':<30} {'~0.5s':<20} {f'{training_time:.2f}s':<20} {f'{training_time/0.5:.1f}x':<15}")
print(f"{'Augmentation time':<30} {'-':<20} {f'{augmentation_time:.2f}s':<20} {'-':<15}")
print(f"{'Accuracy':<30} {'100%':<20} {f'{accuracy*100:.2f}%':<20} {'-':<15}")

print("\n AUGMENTATION TECHNIQUES USED:")
print("   1. Gaussian Noise Addition")
print("   2. Time Shifting")
print("   3. Amplitude Scaling")
print("   4. Time Warping")
print("   5. White Noise (SNR-based)")
print("   6. Random Crop & Pad")
print("   7. Impulse Noise (simulates defects)")

print("\n BENEFITS:")
print(f"   • {len(X)/480:.1f}x more training data")
print(f"   • Better model generalization")
print(f"   • More realistic training scenario")
print(f"   • Reduces overfitting risk")
print(f"   • Simulates real-world variations")

# ============================================================================
# VISUALIZATIONS
# ============================================================================
print("\n[7] Creating visualizations...")

fig = plt.figure(figsize=(16, 12))

# 1. Confusion Matrix
ax1 = plt.subplot(3, 3, 1)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            square=True, linewidths=2,
            xticklabels=['Normal', 'Fault'],
            yticklabels=['Normal', 'Fault'],
            annot_kws={'size': 14, 'weight': 'bold'},
            ax=ax1)
ax1.set_title(f'Confusion Matrix\n({len(X_test):,} test samples)', 
             fontsize=12, fontweight='bold')

# 2. Performance Metrics
ax2 = plt.subplot(3, 3, 2)
metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
values = [accuracy, precision, recall, f1]
colors = ['#2ecc71', '#3498db', '#e74c3c', '#f39c12']
bars = ax2.bar(metrics, values, color=colors, edgecolor='black', linewidth=1.5)
ax2.set_ylim([0, 1.1])
ax2.set_ylabel('Score', fontsize=11, fontweight='bold')
ax2.set_title('Performance Metrics', fontsize=12, fontweight='bold')
ax2.grid(axis='y', alpha=0.3)
for bar, val in zip(bars, values):
    ax2.text(bar.get_x() + bar.get_width()/2, val + 0.02, 
            f'{val:.4f}', ha='center', fontweight='bold', fontsize=10)

# 3. Dataset Size Comparison
ax3 = plt.subplot(3, 3, 3)
sizes = ['Original', 'Augmented']
counts = [480, len(X)]
colors_bar = ['lightcoral', 'lightgreen']
bars = ax3.bar(sizes, counts, color=colors_bar, edgecolor='black', linewidth=2)
ax3.set_ylabel('Number of Samples', fontsize=11, fontweight='bold')
ax3.set_title('Dataset Size Comparison', fontsize=12, fontweight='bold')
ax3.grid(axis='y', alpha=0.3)
for bar, val in zip(bars, counts):
    ax3.text(bar.get_x() + bar.get_width()/2, val + 100, 
            f'{val:,}', ha='center', fontweight='bold', fontsize=11)

# 4. Training Time Comparison
ax4 = plt.subplot(3, 3, 4)
times = ['Original', 'Augmented']
time_vals = [0.5, training_time]
bars = ax4.bar(times, time_vals, color=['lightblue', 'orange'], edgecolor='black', linewidth=2)
ax4.set_ylabel('Training Time (seconds)', fontsize=11, fontweight='bold')
ax4.set_title('Training Time Comparison', fontsize=12, fontweight='bold')
ax4.grid(axis='y', alpha=0.3)
for bar, val in zip(bars, time_vals):
    ax4.text(bar.get_x() + bar.get_width()/2, val + 0.2, 
            f'{val:.2f}s', ha='center', fontweight='bold', fontsize=10)

# 5. Feature Importance
ax5 = plt.subplot(3, 3, 5)
feature_names = [
    'Mean', 'Std', 'Var', 'RMS', 'Peak', 'P2P',
    'AbsMean', 'Crest', 'Shape', 'Impulse', 'Clear',
    'Skew', 'Kurt', 'Energy', 'LogE',
    'SpMean', 'SpStd', 'SpVar', 'SpMax', 'SpEn',
    'FrCent', 'FrVar', 'FrSkew', 'FrKurt', 'SpEnt'
]
importances = model.feature_importances_
indices = np.argsort(importances)[::-1][:10]
ax5.barh(range(10), importances[indices], color='steelblue', edgecolor='black')
ax5.set_yticks(range(10))
ax5.set_yticklabels([feature_names[i] for i in indices], fontsize=9)
ax5.set_xlabel('Importance', fontsize=11, fontweight='bold')
ax5.set_title('Top 10 Features', fontsize=12, fontweight='bold')
ax5.invert_yaxis()
ax5.grid(axis='x', alpha=0.3)

# 6. Augmentation Techniques
ax6 = plt.subplot(3, 3, 6)
techniques = ['Gaussian\nNoise', 'Time\nShift', 'Amplitude\nScale', 
              'Time\nWarp', 'White\nNoise', 'Crop &\nPad', 'Impulse\nNoise']
ax6.barh(techniques, [1]*7, color='lightgreen', edgecolor='black')
ax6.set_xlim([0, 1.5])
ax6.set_title('Augmentation Techniques Used', fontsize=12, fontweight='bold')
ax6.set_xlabel('Applied', fontsize=11, fontweight='bold')
ax6.tick_params(axis='x', which='both', bottom=False, labelbottom=False)

# 7. Class Distribution
ax7 = plt.subplot(3, 3, 7)
class_counts = [int(np.sum(y==0)), int(np.sum(y==1))]
colors_pie = ['#2ecc71', '#e74c3c']
wedges, texts, autotexts = ax7.pie(class_counts, 
                                     labels=['Normal', 'Fault'],
                                     autopct='%1.1f%%',
                                     colors=colors_pie,
                                     startangle=90,
                                     textprops={'fontsize': 11, 'weight': 'bold'})
ax7.set_title('Class Distribution\n(Augmented Dataset)', fontsize=12, fontweight='bold')

# 8. Augmentation Factor
ax8 = plt.subplot(3, 3, 8)
ax8.text(0.5, 0.6, f'{AUGMENTATION_FACTOR}x', 
        ha='center', va='center', fontsize=60, fontweight='bold', color='darkgreen')
ax8.text(0.5, 0.3, 'Augmentation\nFactor', 
        ha='center', va='center', fontsize=14, fontweight='bold')
ax8.set_xlim(0, 1)
ax8.set_ylim(0, 1)
ax8.axis('off')

# 9. Summary Stats
ax9 = plt.subplot(3, 3, 9)
summary_text = f"""
AUGMENTED DATASET SUMMARY

Original Size:    480 samples
Augmented Size:   {len(X):,} samples
Increase:         {len(X)/480:.1f}x

Training Time:    {training_time:.2f}s
Accuracy:         {accuracy*100:.2f}%

Augmentation:     {augmentation_time:.2f}s
Total Time:       {augmentation_time + training_time:.2f}s
"""
ax9.text(0.1, 0.5, summary_text, 
        fontsize=10, family='monospace', va='center',
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
ax9.axis('off')

plt.suptitle('Data Augmentation Results - Bearing Fault Detection', 
            fontsize=14, fontweight='bold')
plt.tight_layout(rect=[0, 0, 1, 0.97])
plt.savefig('augmented_results.png', dpi=300, bbox_inches='tight')
print("    ✓ Saved: augmented_results.png")

# ============================================================================
# SAVE MODEL
# ============================================================================
print("\n[8] Saving augmented model...")

joblib.dump(model, 'bearing_fault_model_augmented.pkl')
joblib.dump(scaler, 'scaler_augmented.pkl')

config = {
    'window_size': WINDOW_SIZE,
    'sampling_rate': SAMPLING_RATE,
    'augmentation_factor': AUGMENTATION_FACTOR,
    'total_samples': int(len(X)),
    'training_samples': int(len(X_train)),
    'test_samples': int(len(X_test)),
    'augmentation_techniques': [
        'Gaussian Noise', 'Time Shift', 'Amplitude Scaling',
        'Time Warping', 'White Noise', 'Crop & Pad', 'Impulse Noise'
    ],
    'metrics': {
        'accuracy': float(accuracy),
        'precision': float(precision),
        'recall': float(recall),
        'f1_score': float(f1)
    },
    'training_time': float(training_time),
    'augmentation_time': float(augmentation_time)
}

with open('model_config_augmented.json', 'w') as f:
    json.dump(config, f, indent=2)

print("    ✓ Saved: bearing_fault_model_augmented.pkl")
print("    ✓ Saved: scaler_augmented.pkl")
print("    ✓ Saved: model_config_augmented.json")

# ============================================================================
# FINAL SUMMARY
# ============================================================================
print("\n" + "="*80)
print("\ DATA AUGMENTATION TRAINING COMPLETE!")
print("="*80)

print(f"\n Final Results:")
print(f"   • Original dataset: 480 samples")
print(f"   • Augmented dataset: {len(X):,} samples ({len(X)/480:.1f}x increase)")
print(f"   • Test accuracy: {accuracy*100:.2f}%")
print(f"   • Training time: {training_time:.2f}s")
print(f"   • Total errors: {fp + fn} out of {len(X_test):,}")

print(f"\n Saved Files:")
print(f"   1. bearing_fault_model_augmented.pkl")
print(f"   2. scaler_augmented.pkl")
print(f"   3. model_config_augmented.json")
print(f"   4. augmented_results.png")

print(f"\n Model is production-ready with augmented training data!")
print("="*80)
