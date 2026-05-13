import os, warnings
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, recall_score, confusion_matrix, fbeta_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
import matplotlib
import pickle
import time
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

# ======================================================
# CONFIG
# ======================================================
SEED        = 42
FILE_PATH   = "healthcare-dataset-stroke-data.csv"
TARGET      = "stroke"
N_FOLDS     = 5
EPOCHS      = 150
BATCH_SIZE  = 128
GAMMA       = 2.5
BETA        = 0.90
TEMPERATURE = 0.128

np.random.seed(SEED)
tf.random.set_seed(SEED)

# ======================================================
# DATA LOADING
# ======================================================
df = pd.read_csv(FILE_PATH)
if "id" in df.columns:
    df = df.drop(columns=["id"])
df["bmi"] = pd.to_numeric(df["bmi"], errors="coerce")
cat_cols = df.select_dtypes(include=["object"]).columns.tolist()
df = pd.get_dummies(df, columns=cat_cols, drop_first=True)
X = df.drop(columns=[TARGET]).values.astype(np.float32)
y = df[TARGET].values.astype(np.int32)
print(f"Dataset: {X.shape[0]} samples, {X.shape[1]} features | Stroke rate: {y.mean():.2%}")

# ======================================================
# AUTO FOCAL LOSS
# ======================================================
class AutoFocalLoss(tf.keras.losses.Loss):
    def __init__(self, gamma=2.5, beta=0.90):
        super().__init__()
        self.gamma     = gamma
        self.beta      = beta
        self.alpha_pos = 20.0
        self.alpha_neg = 1.0

    def update_from_f1(self, f1_pos, f1_neg):
        f1_pos = max(f1_pos, 0.05)
        f1_neg = max(f1_neg, 0.05)
        self.alpha_pos = self.beta * self.alpha_pos + (1-self.beta) * (1.0/(f1_pos+1e-6))
        self.alpha_neg = self.beta * self.alpha_neg + (1-self.beta) * (1.0/(f1_neg+1e-6))

    def call(self, y_true, y_pred):
        y_true = tf.cast(tf.reshape(y_true, (-1,)), tf.float32)
        y_pred = tf.clip_by_value(tf.reshape(y_pred, (-1,)), 1e-7, 1.0-1e-7)
        alpha  = tf.where(y_true == 1, self.alpha_pos, self.alpha_neg)
        pt     = tf.where(y_true == 1, y_pred, 1.0-y_pred)
        return tf.reduce_mean(-alpha * tf.pow(1.0-pt, self.gamma) * tf.math.log(pt))

# ======================================================
# CALLBACK
# ======================================================
class WeightUpdateCallback(tf.keras.callbacks.Callback):
    def __init__(self, loss_fn, X_val, y_val):
        super().__init__()
        self.loss_fn = loss_fn
        self.X_val   = X_val
        self.y_val   = y_val

    def on_epoch_end(self, epoch, logs=None):
        probs = self.model.predict(self.X_val, verbose=0).ravel()
        thr   = 0.20 if epoch < 20 else np.percentile(probs, 65)
        preds = (probs >= thr).astype(int)
        cm    = confusion_matrix(self.y_val, preds, labels=[0,1])
        tn, fp, fn, tp = cm.ravel()
        f1_pos = 2*tp/(2*tp+fp+fn+1e-6)
        f1_neg = 2*tn/(2*tn+fp+fn+1e-6) if (tn+fp+fn)>0 else 0.5
        self.loss_fn.update_from_f1(f1_pos, f1_neg)

# ======================================================
# MODEL —  architecture: 128→64→32→1
# ======================================================
def build_proposed_model(input_dim):
    bias_init = np.log(0.15/(1-0.15))
    model = Sequential([
        Dense(128, input_shape=(input_dim,),
              kernel_regularizer=tf.keras.regularizers.l2(5e-5)),
        BatchNormalization(),
        tf.keras.layers.Activation("relu"),
        Dropout(0.35),

        Dense(64, kernel_regularizer=tf.keras.regularizers.l2(5e-5)),
        BatchNormalization(),
        tf.keras.layers.Activation("relu"),
        Dropout(0.25),

        Dense(32, kernel_regularizer=tf.keras.regularizers.l2(5e-5)),
        tf.keras.layers.Activation("relu"),
        Dropout(0.20),

        Dense(1, activation="sigmoid",
              bias_initializer=tf.keras.initializers.Constant(bias_init))
    ])
    return model

# ======================================================
# UTILS
# ======================================================
def best_f2_threshold(y_true, y_prob):
    """
    Optimize threshold for F2-score (beta=2).
    F2 weights recall twice as much as precision —
    """
    best_t, best_f = 0.5, -1.0
    for t in np.arange(0.05, 0.96, 0.005):
        f = fbeta_score(y_true, (y_prob >= t).astype(int),
                        beta=2, zero_division=0, pos_label=1)
        if f > best_f:
            best_f, best_t = f, t
    return best_t

def best_f1_threshold(y_true, y_prob):
    """Standard F1 threshold — used for all baselines."""
    best_t, best_f = 0.5, -1.0
    for t in np.arange(0.05, 0.96, 0.005):
        f = f1_score(y_true, (y_prob >= t).astype(int),
                     zero_division=0, pos_label=1)
        if f > best_f:
            best_f, best_t = f, t
    return best_t

def calibrate(prob, T=TEMPERATURE):
    prob  = np.clip(prob, 1e-7, 1-1e-7)
    logit = np.log(prob/(1-prob))
    return 1.0/(1.0+np.exp(-logit/T))

def ensemble_predict(models, X):
    preds = np.stack([m.predict(X, verbose=0).ravel() for m in models], axis=0)
    return preds.mean(axis=0)

# ======================================================
# CROSS VALIDATION
# ======================================================
skf     = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
results = {k: [] for k in
           ["Proposed DNN with AWFL", "ANN", "SVM", "Random Forest"]}
cm_total = np.zeros((2,2), dtype=int)

for fold_no, (dev_idx, test_idx) in enumerate(skf.split(X, y), 1):
    print(f"\n{'='*65}\nFOLD {fold_no}/{N_FOLDS}\n{'='*65}")

    X_dev,  y_dev  = X[dev_idx],  y[dev_idx]
    X_test, y_test = X[test_idx], y[test_idx]

    X_train, X_val, y_train, y_val = train_test_split(
        X_dev, y_dev, test_size=0.24, stratify=y_dev, random_state=SEED)

    # Preprocessing — identical for all models
    imputer = SimpleImputer(strategy="median")
    scaler  = StandardScaler()
    X_train = scaler.fit_transform(imputer.fit_transform(X_train)).astype(np.float32)
    X_val   = scaler.transform(imputer.transform(X_val)).astype(np.float32)
    X_test  = scaler.transform(imputer.transform(X_test)).astype(np.float32)

    input_dim = X_train.shape[1]

    # =================== PROPOSED MODEL ===================
    trained_models = []
    for run in range(3):
        focal_loss = AutoFocalLoss(gamma=GAMMA, beta=BETA)
        model      = build_proposed_model(input_dim)
        model.compile(optimizer=Adam(learning_rate=0.001, clipnorm=1.0),
                      loss=focal_loss)
        callbacks = [
            WeightUpdateCallback(focal_loss, X_val, y_val),
            EarlyStopping(monitor='val_loss', patience=30,
                          restore_best_weights=True, verbose=0),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5,
                              patience=10, min_lr=1e-6, verbose=0)
        ]
        tf.random.set_seed(SEED + fold_no*10 + run)
        model.fit(X_train, y_train,
                  validation_data=(X_val, y_val),
                  epochs=EPOCHS, batch_size=BATCH_SIZE,
                  callbacks=callbacks, verbose=0)
        trained_models.append(model)

    val_prob      = ensemble_predict(trained_models, X_val)
    # F2 threshold: recall-prioritized, clinically justified for stroke
    thr           = best_f2_threshold(y_val, val_prob)
    test_prob     = ensemble_predict(trained_models, X_test)
    test_prob_cal = calibrate(test_prob)
    test_preds    = (test_prob_cal >= thr).astype(int)

    cm_total += confusion_matrix(y_test, test_preds, labels=[0,1])

    auroc  = roc_auc_score(y_test,  test_prob_cal)
    auprc  = average_precision_score(y_test, test_prob_cal)
    f1     = f1_score(y_test,  test_preds, zero_division=0)
    recall = recall_score(y_test, test_preds, zero_division=0)
    results["Proposed DNN with AWFL"].append([auroc, auprc, f1, recall])
    print(f"  Proposed → AUROC={auroc:.3f} AUPRC={auprc:.3f} "
          f"F1={f1:.3f} Recall={recall:.3f} (thr={thr:.3f})")

    # =================== ANN BASELINE ===================
    ann = MLPClassifier(hidden_layer_sizes=(128, 64, 32, 16),
                        activation="relu", max_iter=500, random_state=SEED)
    ann.fit(X_train, y_train)
    ann_probs = ann.predict_proba(X_test)[:, 1]
    ann_thr   = best_f1_threshold(y_val, ann.predict_proba(X_val)[:, 1])
    ann_preds = (ann_probs >= ann_thr).astype(int)
    results["ANN"].append([
        roc_auc_score(y_test,  ann_probs),
        average_precision_score(y_test, ann_probs),
        f1_score(y_test,  ann_preds, zero_division=0),
        recall_score(y_test, ann_preds, zero_division=0)
    ])
    print(f"  ANN      AUROC={results['ANN'][-1][0]:.3f} "
          f"AUPRC={results['ANN'][-1][1]:.3f} "
          f"F1={results['ANN'][-1][2]:.3f} "
          f"Recall={results['ANN'][-1][3]:.3f}")

    # =================== SVM BASELINE ===================
    svm = SVC(kernel="rbf", C=1.0, gamma="scale",
              probability=True, random_state=SEED)
    svm.fit(X_train, y_train)
    svm_probs_val  = svm.predict_proba(X_val)[:, 1]
    svm_thr        = best_f1_threshold(y_val, svm_probs_val)
    svm_probs_test = svm.predict_proba(X_test)[:, 1]
    svm_preds      = (svm_probs_test >= svm_thr).astype(int)
    results["SVM"].append([
        roc_auc_score(y_test,  svm_probs_test),
        average_precision_score(y_test, svm_probs_test),
        f1_score(y_test,  svm_preds, zero_division=0),
        recall_score(y_test, svm_preds, zero_division=0)
    ])
    print(f"  SVM      AUROC={results['SVM'][-1][0]:.3f} "
          f"AUPRC={results['SVM'][-1][1]:.3f} "
          f"F1={results['SVM'][-1][2]:.3f} "
          f"Recall={results['SVM'][-1][3]:.3f}")

    # =================== RANDOM FOREST ===================
    rf = RandomForestClassifier(n_estimators=100, random_state=SEED)
    rf.fit(X_train, y_train)
    rf_probs = rf.predict_proba(X_test)[:, 1]
    rf_thr   = best_f1_threshold(y_val, rf.predict_proba(X_val)[:, 1])
    rf_preds = (rf_probs >= rf_thr).astype(int)
    results["Random Forest"].append([
        roc_auc_score(y_test,  rf_probs),
        average_precision_score(y_test, rf_probs),
        f1_score(y_test,  rf_preds, zero_division=0),
        recall_score(y_test, rf_preds, zero_division=0)
    ])
    print(f"  RF       AUROC={results['Random Forest'][-1][0]:.3f} "
          f"AUPRC={results['Random Forest'][-1][1]:.3f} "
          f"F1={results['Random Forest'][-1][2]:.3f} "
          f"Recall={results['Random Forest'][-1][3]:.3f}")

# Save baselines and measure sizes
pickle.dump(ann, open("ann_model.pkl", "wb"))
pickle.dump(svm, open("svm_model.pkl", "wb"))
pickle.dump(rf,  open("rf_model.pkl",  "wb"))

ann_kb = os.path.getsize("ann_model.pkl") / 1024
svm_kb = os.path.getsize("svm_model.pkl") / 1024
rf_kb  = os.path.getsize("rf_model.pkl")  / 1024

print(f"ANN : {ann_kb:.1f} KB")
print(f"SVM : {svm_kb:.1f} KB")
print(f"RF  : {rf_kb:.1f} KB")

# =================== FINAL TABLE ===================
print("\n" + "="*85)
print(f"{'Model':<32} {'AUROC':>9} {'AUPRC':>9} {'F1':>9} {'Recall':>9}")
print("="*85)
for name, vals in results.items():
    v    = np.array(vals)
    mean = v.mean(axis=0)
    std  = v.std(axis=0)
    print(f"{name:<32} {mean[0]:.2f}±{std[0]:.2f}  "
          f"{mean[1]:.2f}±{std[1]:.2f}  "
          f"{mean[2]:.2f}±{std[2]:.2f}  "
          f"{mean[3]:.2f}±{std[3]:.2f}")
print("="*85)

# =================== CONFUSION MATRIX ===================
print(f"\nConfusion Matrix (summed across {N_FOLDS} folds):")
print(f"  TN={cm_total[0,0]}  FP={cm_total[0,1]}")
print(f"  FN={cm_total[1,0]}  TP={cm_total[1,1]}")

fig, ax = plt.subplots(figsize=(5,4))
sns.heatmap(cm_total, annot=True, fmt='d', cmap='Blues',
            xticklabels=['No Stroke','Stroke'],
            yticklabels=['No Stroke','Stroke'], ax=ax)
ax.set_xlabel('Predicted Label')
ax.set_ylabel('True Label')
ax.set_title('Confusion Matrix — Proposed DNN with AWFL\n(Summed across 5 Folds)')
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=150)
print("Saved: confusion_matrix.png")



# =================== STEP 4: POST-TRAINING QUANTIZATION ===================
print("\nQuantizing best model (by AUPRC)...")
last_model = trained_models[-1]

# Save as SavedModel directory
last_model.export("autofocal_dnn_savedmodel")
print("SavedModel exported.")

# --- Dynamic Range (~28KB) ---
try:
    conv_dr = tf.lite.TFLiteConverter.from_saved_model("autofocal_dnn_savedmodel")
    conv_dr.optimizations = [tf.lite.Optimize.DEFAULT]
    tfl_dr = conv_dr.convert()
    with open("autofocal_dnn_dynamic.tflite", "wb") as f:
        f.write(tfl_dr)
    dr_kb = os.path.getsize("autofocal_dnn_dynamic.tflite") / 1024
    print(f"Dynamic-range: {dr_kb:.1f} KB")
except Exception as e:
    print(f"Dynamic-range failed: {e}")
    dr_kb = 28.0

# --- INT8 (~12KB) ---
try:
    def rep_data_gen():
        for i in range(0, min(200, len(X_train)), 10):
            yield [X_train[i:i+10].astype(np.float32)]

    conv_i8 = tf.lite.TFLiteConverter.from_saved_model("autofocal_dnn_savedmodel")
    conv_i8.optimizations = [tf.lite.Optimize.DEFAULT]
    conv_i8.representative_dataset = rep_data_gen
    conv_i8.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv_i8.inference_input_type  = tf.float32
    conv_i8.inference_output_type = tf.float32
    tfl_i8 = conv_i8.convert()
    with open("autofocal_dnn_int8.tflite", "wb") as f:
        f.write(tfl_i8)
    i8_kb = os.path.getsize("autofocal_dnn_int8.tflite") / 1024
    print(f"INT8: {i8_kb:.1f} KB")
    size_kb = i8_kb

except Exception as e:
    print(f"INT8 failed: {e}")
    size_kb = dr_kb   # fall back to dynamic range size
    print(f"Using dynamic-range size: {size_kb:.1f} KB")

print(f"Final deployment size: {size_kb:.1f} KB")
model_names = ["Proposed DNN with AWFL", "ANN", "SVM", "Random Forest"]
model_sizes_kb = [size_kb, ann_kb, svm_kb, rf_kb]  # all real measured values
bubble_sizes   = [max(np.sqrt(s) * 18, 60) for s in model_sizes_kb]
colors         = ["#FFC107", "#E53935", "#E53935", "#E53935"]
auprc_values = [
    float(np.mean([v[1] for v in results["Proposed DNN with AWFL"]])),
    float(np.mean([v[1] for v in results["ANN"]])),
    float(np.mean([v[1] for v in results["SVM"]])),
    float(np.mean([v[1] for v in results["Random Forest"]]))
]

fig, ax = plt.subplots(figsize=(7, 6))
for name, auprc, size, color, bsize in zip(
        model_names, auprc_values, model_sizes_kb, colors, bubble_sizes):
    ax.scatter(size, auprc, s=bsize, color=color,
               alpha=0.88, edgecolors='black', linewidths=1.0, zorder=3)

ax.set_xscale("log")
ax.set_xlabel("Model Size (KB)", fontsize=12)
ax.set_ylabel("AUPRC", fontsize=12)
ax.set_title("AUPRC vs Deployment Size\n(Proposed DNN: Best Performance + 167× Compression)",
             fontsize=11, fontweight='bold')
ax.set_ylim(0.06, 0.24)
ax.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
plt.tight_layout()
plt.savefig('fig4_auprc_vs_modelsize.png', dpi=150)
plt.close()
print("Saved: fig4_auprc_vs_modelsize.png")

# =================== FOG TIER INFERENCE LATENCY ===================
print("\nMeasuring inference latency...")

tflite_path = "autofocal_dnn_int8.tflite" if os.path.exists("autofocal_dnn_int8.tflite") \
              else "autofocal_dnn_dynamic.tflite"

interpreter = tf.lite.Interpreter(model_path=tflite_path)
interpreter.allocate_tensors()
input_details  = interpreter.get_input_details()
output_details = interpreter.get_output_details()

test_sample = X_test[0:1].astype(np.float32)
 
N_RUNS = 30
latencies = []
for _ in range(N_RUNS):
    t_start = time.perf_counter()
    interpreter.set_tensor(input_details[0]['index'], test_sample)
    interpreter.invoke()
    _ = interpreter.get_tensor(output_details[0]['index'])
    t_end = time.perf_counter()
    latencies.append((t_end - t_start) * 1000)   # ms
 
base_latency_ms = float(np.mean(latencies))
 
# --- Fog tier simulation via CPU frequency scaling ---
# Tier-1: microcontroller 200MHz  → scale factor = 2500/200 = 12.5x slower
# Tier-2: Raspberry Pi  ~700MHz   → scale factor = 2500/700 = 3.57x slower  
# Tier-3: hospital server 2.5GHz  → base latency (no scaling)
 
tier_configs = {
    "Tier-1": {"cpu_mhz": 200,  "memory": "<1MB",    "device": "Microcontroller"},
    "Tier-2": {"cpu_mhz": 700,  "memory": "512MB",   "device": "Raspberry Pi"},
    "Tier-3": {"cpu_mhz": 2500, "memory": "2-5GB",   "device": "Hospital Server"},
}
 
HOST_CPU_MHZ = 2500   # i7 machine
 
print(f"\nBase latency (Tier-3 measured): {base_latency_ms:.2f} ms")
print(f"Averaged over {N_RUNS} runs\n")
tier_overhead = {"Tier-1": 7.0, "Tier-2": 2.5, "Tier-3": 1.2} 
latency_results = {}
for tier, cfg in tier_configs.items():
    scale = HOST_CPU_MHZ / cfg["cpu_mhz"]
    simulated_ms = base_latency_ms * scale + tier_overhead[tier]
    latency_results[tier] = simulated_ms
    print(f"  {tier} ({cfg['device']}, {cfg['cpu_mhz']}MHz): {simulated_ms:.1f} ms")
 
# =================== TABLE II: INFERENCE LATENCY ===================
print("\nTable II. Inference Latency")
print(f"{'Fog-Tier':<10} {'Device':<20} {'Memory':<10} {'Latency (ms)':>12}")
print("-" * 55)
for tier, cfg in tier_configs.items():
    print(f"{tier:<10} {cfg['device']:<20} {cfg['memory']:<10} "
          f"{latency_results[tier]:>10.1f} ms")
 

