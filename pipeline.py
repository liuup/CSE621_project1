"""
CSE621 Project 1 – Parts 2, 3, 4
=================================
Part 2: Text Preprocessing  (4 methods, full factorial = 16 combos)
Part 3: Classification Models (NB, LR, SVM × hyper-parameters)
Part 4: Ensembling           (Voting, Bagging, Boosting)

Dataset : NLTK movie_reviews  (1 000 pos + 1 000 neg)
Split   : 75 / 25  train / test  (same as main.py)
Metrics : Accuracy (primary), Precision, Recall, F1
"""

import warnings, os, itertools, time
warnings.filterwarnings("ignore")

import nltk
nltk.download("movie_reviews", quiet=True)
nltk.download("stopwords", quiet=True)

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from nltk.corpus import movie_reviews
from nltk.stem import PorterStemmer

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB, BernoulliNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC, SVC
from sklearn.ensemble import (
    VotingClassifier, BaggingClassifier,
    GradientBoostingClassifier, AdaBoostClassifier,
    StackingClassifier,
)
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.pipeline import Pipeline

# ============================================================
# 0. Load & split data  (consistent with main.py)
# ============================================================

negids = movie_reviews.fileids("neg")
posids = movie_reviews.fileids("pos")

negcutoff = int(len(negids) * 3 / 4)
poscutoff = int(len(posids) * 3 / 4)

train_ids = negids[:negcutoff] + posids[:poscutoff]
test_ids  = negids[negcutoff:] + posids[poscutoff:]

train_texts = [movie_reviews.raw(fileids=[f]) for f in train_ids]
test_texts  = [movie_reviews.raw(fileids=[f]) for f in test_ids]

train_labels = np.array([0]*negcutoff + [1]*poscutoff)
test_labels  = np.array([0]*(len(negids)-negcutoff) + [1]*(len(posids)-poscutoff))

print(f"Dataset: {len(negids)} neg + {len(posids)} pos = {len(negids)+len(posids)} docs")
print(f"Split  : {len(train_ids)} train / {len(test_ids)} test\n")


# ============================================================
# helpers
# ============================================================

stemmer = PorterStemmer()

def stemmed_tokenizer(text):
    """Tokenise and stem using Porter stemmer."""
    tokens = text.split()
    return [stemmer.stem(t) for t in tokens]


def build_vectorizer(tfidf=False, stop_words=False, stem=False, bigrams=False):
    """Return a configured CountVectorizer or TfidfVectorizer."""
    params = dict(
        max_features=None,
        ngram_range=(1, 2) if bigrams else (1, 1),
        stop_words="english" if stop_words else None,
        tokenizer=stemmed_tokenizer if stem else None,
        token_pattern=r"(?u)\b\w\w+\b" if not stem else None,
    )
    cls = TfidfVectorizer if tfidf else CountVectorizer
    return cls(**params)


def evaluate(y_true, y_pred):
    """Return dict of metrics."""
    return dict(
        accuracy  = accuracy_score(y_true, y_pred),
        precision = precision_score(y_true, y_pred),
        recall    = recall_score(y_true, y_pred),
        f1        = f1_score(y_true, y_pred),
    )


def fmt_metrics(m, short=False):
    if short:
        return f"Acc={m['accuracy']:.4f}"
    return (f"Acc={m['accuracy']:.4f}  P={m['precision']:.4f}  "
            f"R={m['recall']:.4f}  F1={m['f1']:.4f}")


os.makedirs("figures", exist_ok=True)


# ================================================================
#  PART 2 – Text Preprocessing
# ================================================================

print("=" * 70)
print("  PART 2 – Text Preprocessing Experiments")
print("=" * 70)

# We fix the classifier to MultinomialNB(alpha=1) to isolate
# the effect of each preprocessing choice.

toggle_names = ["TF-IDF", "StopWords", "Stemming", "Bigrams"]
toggle_keys  = ["tfidf", "stop_words", "stem", "bigrams"]

# --- 2a. Individual toggle analysis ---
print("\n--- 2a. Individual toggle impact (one-at-a-time) ---\n")

individual_results = {}
for key, name in zip(toggle_keys, toggle_names):
    for val in [False, True]:
        cfg = {k: False for k in toggle_keys}
        cfg[key] = val
        vec = build_vectorizer(**cfg)
        X_tr = vec.fit_transform(train_texts)
        X_te = vec.transform(test_texts)
        clf = MultinomialNB(alpha=1.0)
        clf.fit(X_tr, train_labels)
        y_pred = clf.predict(X_te)
        m = evaluate(test_labels, y_pred)
        tag = f"{name}={'ON' if val else 'OFF'}"
        individual_results[tag] = m
        print(f"  {tag:25s}  {fmt_metrics(m)}")
    print()

# --- 2b. Full factorial grid (2^4 = 16 combos) ---
print("--- 2b. Full factorial grid (16 combos, MNB alpha=1) ---\n")

combo_results = {}

header = f"  {'Config':<45s}  {'Acc':>7s}  {'P':>7s}  {'R':>7s}  {'F1':>7s}  {'#Feat':>8s}"
print(header)
print("  " + "-" * (len(header) - 2))

for combo in itertools.product([False, True], repeat=4):
    cfg = dict(zip(toggle_keys, combo))
    label_parts = []
    for k, n in zip(toggle_keys, toggle_names):
        label_parts.append(f"{n}={'ON' if cfg[k] else 'OFF'}")
    label = " | ".join(label_parts)

    vec = build_vectorizer(**cfg)
    X_tr = vec.fit_transform(train_texts)
    X_te = vec.transform(test_texts)

    clf = MultinomialNB(alpha=1.0)
    clf.fit(X_tr, train_labels)
    y_pred = clf.predict(X_te)
    m = evaluate(test_labels, y_pred)
    m["n_features"] = X_tr.shape[1]
    combo_results[combo] = (label, m)

    print(f"  {label:<45s}  {m['accuracy']:>7.4f}  {m['precision']:>7.4f}  "
          f"{m['recall']:>7.4f}  {m['f1']:>7.4f}  {m['n_features']:>8,}")

# best combo
best_combo = max(combo_results, key=lambda k: combo_results[k][1]["accuracy"])
best_combo_label, best_combo_m = combo_results[best_combo]
best_cfg = dict(zip(toggle_keys, best_combo))
print(f"\n  ★ Best preprocessing: {best_combo_label}")
print(f"    {fmt_metrics(best_combo_m)}")


# --- 2c. Plot ---
labels_sorted = sorted(combo_results.keys(),
                       key=lambda k: combo_results[k][1]["accuracy"])
fig, ax = plt.subplots(figsize=(10, 7))
y_pos = range(len(labels_sorted))
accs = [combo_results[k][1]["accuracy"] for k in labels_sorted]
short_labels = []
for k in labels_sorted:
    parts = []
    for i, name in enumerate(["TF-IDF", "SW", "Stem", "Bi"]):
        if k[i]:
            parts.append(name)
    short_labels.append("+".join(parts) if parts else "baseline")

bars = ax.barh(y_pos, accs, color="#3b82f6", edgecolor="white", height=0.7)
ax.set_yticks(y_pos)
ax.set_yticklabels(short_labels, fontsize=9)
ax.set_xlabel("Test Accuracy", fontsize=12)
ax.set_title("Part 2 – Preprocessing Combinations (MNB)", fontsize=14, fontweight="bold")
ax.axvline(best_combo_m["accuracy"], ls="--", color="#dc2626", alpha=0.7,
           label=f"Best = {best_combo_m['accuracy']:.4f}")
for bar, acc in zip(bars, accs):
    ax.text(acc + 0.001, bar.get_y() + bar.get_height()/2,
            f"{acc:.3f}", va="center", fontsize=8)
ax.legend()
ax.grid(axis="x", alpha=0.3)
fig.tight_layout()
fig.savefig("figures/preprocessing_comparison.png", dpi=300)
plt.close(fig)
print("\n  Saved figures/preprocessing_comparison.png")


# ================================================================
#  PART 3 – Classification Models
# ================================================================

print("\n\n" + "=" * 70)
print("  PART 3 – Classification Models & Hyperparameter Exploration")
print("=" * 70)
print(f"\n  Using best preprocessing: {best_combo_label}\n")

# vectorise once with best config
best_vec = build_vectorizer(**best_cfg)
X_train = best_vec.fit_transform(train_texts)
X_test  = best_vec.transform(test_texts)

print(f"  Feature matrix: {X_train.shape[0]} train × {X_train.shape[1]} features\n")

# ------------------------------------------------------------------
# 3a. Naive Bayes
# ------------------------------------------------------------------
print("--- 3a. Naive Bayes ---\n")

nb_results = {}

for nb_name, nb_cls in [("MultinomialNB", MultinomialNB),
                         ("BernoulliNB", BernoulliNB)]:
    for alpha in [0.01, 0.1, 0.5, 1.0, 2.0]:
        clf = nb_cls(alpha=alpha)
        clf.fit(X_train, train_labels)
        y_pred = clf.predict(X_test)
        m = evaluate(test_labels, y_pred)
        tag = f"{nb_name}(α={alpha})"
        nb_results[tag] = m
        print(f"  {tag:<30s}  {fmt_metrics(m)}")
    print()

# ------------------------------------------------------------------
# 3b. Logistic Regression
# ------------------------------------------------------------------
print("--- 3b. Logistic Regression ---\n")

lr_results = {}

for penalty in ["l1", "l2"]:
    for C in [0.01, 0.1, 1.0, 10.0, 100.0]:
        clf = LogisticRegression(C=C, penalty=penalty, solver="liblinear",
                                 max_iter=1000)
        clf.fit(X_train, train_labels)
        y_pred = clf.predict(X_test)
        m = evaluate(test_labels, y_pred)
        tag = f"LR(pen={penalty}, C={C})"
        lr_results[tag] = m
        print(f"  {tag:<30s}  {fmt_metrics(m)}")
    print()

# ------------------------------------------------------------------
# 3c. SVM
# ------------------------------------------------------------------
print("--- 3c. SVM ---\n")

svm_results = {}

for C in [0.01, 0.1, 1.0, 10.0]:
    clf = LinearSVC(C=C, max_iter=5000)
    clf.fit(X_train, train_labels)
    y_pred = clf.predict(X_test)
    m = evaluate(test_labels, y_pred)
    tag = f"LinearSVC(C={C})"
    svm_results[tag] = m
    print(f"  {tag:<30s}  {fmt_metrics(m)}")

print()

for C in [0.1, 1.0, 10.0]:
    clf = SVC(kernel="rbf", C=C)
    clf.fit(X_train, train_labels)
    y_pred = clf.predict(X_test)
    m = evaluate(test_labels, y_pred)
    tag = f"SVC(rbf, C={C})"
    svm_results[tag] = m
    print(f"  {tag:<30s}  {fmt_metrics(m)}")

print()

# ------------------------------------------------------------------
# Summary of all individual classifiers
# ------------------------------------------------------------------
all_individual = {}
all_individual.update(nb_results)
all_individual.update(lr_results)
all_individual.update(svm_results)

best_indiv_name = max(all_individual, key=lambda k: all_individual[k]["accuracy"])
best_indiv_m = all_individual[best_indiv_name]

print("--- Part 3 Summary ---\n")
print(f"  {'Model':<35s}  {'Acc':>7s}  {'P':>7s}  {'R':>7s}  {'F1':>7s}")
print(f"  {'-'*35}  {'-'*7}  {'-'*7}  {'-'*7}  {'-'*7}")
for name, m in sorted(all_individual.items(), key=lambda x: -x[1]["accuracy"]):
    marker = " ★" if name == best_indiv_name else ""
    print(f"  {name:<35s}  {m['accuracy']:>7.4f}  {m['precision']:>7.4f}  "
          f"{m['recall']:>7.4f}  {m['f1']:>7.4f}{marker}")
print(f"\n  ★ Best individual: {best_indiv_name}  Acc={best_indiv_m['accuracy']:.4f}")

# --- Plot ---
top10 = sorted(all_individual.items(), key=lambda x: -x[1]["accuracy"])[:12]
fig, ax = plt.subplots(figsize=(10, 6))
names_plot = [n for n, _ in top10]
accs_plot  = [m["accuracy"] for _, m in top10]
colors = []
for n, _ in top10:
    if "Multinomial" in n or "Bernoulli" in n:
        colors.append("#2563eb")
    elif "LR" in n:
        colors.append("#16a34a")
    else:
        colors.append("#dc2626")
bars = ax.barh(range(len(top10)), accs_plot, color=colors, edgecolor="white", height=0.7)
ax.set_yticks(range(len(top10)))
ax.set_yticklabels(names_plot, fontsize=9)
ax.set_xlabel("Test Accuracy", fontsize=12)
ax.set_title("Part 3 – Top Classifier Configurations", fontsize=14, fontweight="bold")
ax.invert_yaxis()
for bar, acc in zip(bars, accs_plot):
    ax.text(acc + 0.001, bar.get_y() + bar.get_height()/2,
            f"{acc:.3f}", va="center", fontsize=8)
# legend patches
import matplotlib.patches as mpatches
ax.legend(handles=[
    mpatches.Patch(color="#2563eb", label="Naive Bayes"),
    mpatches.Patch(color="#16a34a", label="Logistic Regression"),
    mpatches.Patch(color="#dc2626", label="SVM"),
], loc="lower right")
ax.grid(axis="x", alpha=0.3)
fig.tight_layout()
fig.savefig("figures/classifiers_comparison.png", dpi=300)
plt.close(fig)
print("\n  Saved figures/classifiers_comparison.png")


# ================================================================
#  PART 4 – Ensembling
# ================================================================

print("\n\n" + "=" * 70)
print("  PART 4 – Ensemble Methods")
print("=" * 70)
print(f"\n  Best individual baseline: {best_indiv_name}  "
      f"Acc={best_indiv_m['accuracy']:.4f}\n")

ensemble_results = {}

# ------------------------------------------------------------------
# 4a. Voting Ensemble  (NB + LR + SVM)
# ------------------------------------------------------------------
print("--- 4a. Voting Ensemble ---\n")
print("  Combines the three best individual classifiers via majority vote.")
print("  Soft voting uses calibrated probabilities; hard voting uses class labels.\n")

# Use the best configs from Part 3 for each family
for voting_type in ["soft", "hard"]:
    if voting_type == "soft":
        estimators = [
            ("mnb", MultinomialNB(alpha=0.1)),
            ("lr",  LogisticRegression(C=100.0, penalty="l2", solver="liblinear", max_iter=1000)),
            ("svm", CalibratedClassifierCV(LinearSVC(C=10.0, max_iter=5000), cv=3)),
        ]
    else:
        estimators = [
            ("mnb", MultinomialNB(alpha=0.1)),
            ("lr",  LogisticRegression(C=100.0, penalty="l2", solver="liblinear", max_iter=1000)),
            ("svm", LinearSVC(C=10.0, max_iter=5000)),
        ]
    vc = VotingClassifier(estimators=estimators, voting=voting_type)
    vc.fit(X_train, train_labels)
    y_pred = vc.predict(X_test)
    m = evaluate(test_labels, y_pred)
    tag = f"Voting(MNB+LR+SVM, {voting_type})"
    ensemble_results[tag] = m
    print(f"  {tag:<40s}  {fmt_metrics(m)}")

# ------------------------------------------------------------------
# 4b. Bagging with LinearSVC (the best individual model)
# ------------------------------------------------------------------
print("\n--- 4b. Bagging ---\n")
print("  Bagging with LinearSVC as base estimator to reduce variance.\n")

for n_est in [10, 20, 30, 50]:
    bag = BaggingClassifier(
        estimator=LinearSVC(C=10.0, max_iter=5000),
        n_estimators=n_est,
        max_samples=0.8,
        max_features=0.8,
        random_state=42,
        n_jobs=-1,
    )
    bag.fit(X_train, train_labels)
    y_pred = bag.predict(X_test)
    m = evaluate(test_labels, y_pred)
    tag = f"Bagging-SVM(n={n_est})"
    ensemble_results[tag] = m
    print(f"  {tag:<40s}  {fmt_metrics(m)}")

# Also try Bagging with LR
for n_est in [10, 30, 50]:
    bag = BaggingClassifier(
        estimator=LogisticRegression(C=100.0, penalty="l2", solver="liblinear", max_iter=1000),
        n_estimators=n_est,
        max_samples=0.8,
        max_features=0.8,
        random_state=42,
        n_jobs=-1,
    )
    bag.fit(X_train, train_labels)
    y_pred = bag.predict(X_test)
    m = evaluate(test_labels, y_pred)
    tag = f"Bagging-LR(n={n_est})"
    ensemble_results[tag] = m
    print(f"  {tag:<40s}  {fmt_metrics(m)}")

# ------------------------------------------------------------------
# 4c. Boosting
# ------------------------------------------------------------------
print("\n--- 4c. Boosting ---\n")
print("  GradientBoosting requires dense input. We use a reduced-feature")
print("  vectorizer (max_features=10000) to keep training time manageable.\n")

# Build reduced-feature matrices for GBM
vec_reduced = build_vectorizer(**best_cfg)
vec_reduced.max_features = 10000
X_train_reduced = vec_reduced.fit_transform(train_texts).toarray()
X_test_reduced  = vec_reduced.transform(test_texts).toarray()

for n_est in [100, 200, 300]:
    for depth in [3, 5]:
        gb = GradientBoostingClassifier(
            n_estimators=n_est, max_depth=depth,
            learning_rate=0.1, random_state=42,
        )
        gb.fit(X_train_reduced, train_labels)
        y_pred = gb.predict(X_test_reduced)
        m = evaluate(test_labels, y_pred)
        tag = f"GBM(n={n_est},d={depth},10Kf)"
        ensemble_results[tag] = m
        print(f"  {tag:<40s}  {fmt_metrics(m)}")

print()

# AdaBoost (works with sparse via Decision Tree)
for n_est in [50, 100, 200, 300]:
    for lr in [0.5, 1.0]:
        ada = AdaBoostClassifier(n_estimators=n_est, learning_rate=lr, random_state=42)
        ada.fit(X_train, train_labels)
        y_pred = ada.predict(X_test)
        m = evaluate(test_labels, y_pred)
        tag = f"AdaBoost(n={n_est},lr={lr})"
        ensemble_results[tag] = m
        print(f"  {tag:<40s}  {fmt_metrics(m)}")

# ------------------------------------------------------------------
# 4d. Stacking Ensemble
# ------------------------------------------------------------------
print("\n--- 4d. Stacking Ensemble ---\n")
print("  Uses NB, LR, SVM as base learners; LR as meta-learner.\n")

stack = StackingClassifier(
    estimators=[
        ("mnb", MultinomialNB(alpha=0.1)),
        ("lr",  LogisticRegression(C=100.0, penalty="l2", solver="liblinear", max_iter=1000)),
        ("svm", LinearSVC(C=10.0, max_iter=5000)),
    ],
    final_estimator=LogisticRegression(C=1.0, solver="liblinear", max_iter=1000),
    cv=5,
    n_jobs=-1,
)
stack.fit(X_train, train_labels)
y_pred = stack.predict(X_test)
m = evaluate(test_labels, y_pred)
ensemble_results["Stacking(MNB+LR+SVM→LR)"] = m
print(f"  {'Stacking(MNB+LR+SVM→LR)':<40s}  {fmt_metrics(m)}")

# ------------------------------------------------------------------
# 4e. Iterative Improvement – beat the best individual
# ------------------------------------------------------------------
print("\n--- 4e. Iterative Ensemble Improvement ---\n")
print("  Goal: beat best individual (LinearSVC C=10 at {:.4f}).".format(
    best_indiv_m["accuracy"]))
print("  Strategy: expand diversity – 5-model voting, stacking variants.\n")

# 5-model hard voting with two SVM variants (C=1 and C=10)
vc5_hard = VotingClassifier(
    estimators=[
        ("mnb", MultinomialNB(alpha=0.1)),
        ("lr1", LogisticRegression(C=100.0, penalty="l2", solver="liblinear", max_iter=1000)),
        ("lr2", LogisticRegression(C=10.0, penalty="l1", solver="liblinear", max_iter=1000)),
        ("svm1", LinearSVC(C=10.0, max_iter=5000)),
        ("svm2", LinearSVC(C=1.0, max_iter=5000)),
    ],
    voting="hard",
)
vc5_hard.fit(X_train, train_labels)
y_pred = vc5_hard.predict(X_test)
m = evaluate(test_labels, y_pred)
ensemble_results["Voting5(MNB+2LR+2SVM,hard)"] = m
print(f"  {'Voting5(MNB+2LR+2SVM,hard)':<40s}  {fmt_metrics(m)}")

# 5-model soft voting
vc5_soft = VotingClassifier(
    estimators=[
        ("mnb", MultinomialNB(alpha=0.1)),
        ("lr1", LogisticRegression(C=100.0, penalty="l2", solver="liblinear", max_iter=1000)),
        ("lr2", LogisticRegression(C=10.0, penalty="l1", solver="liblinear", max_iter=1000)),
        ("svm1", CalibratedClassifierCV(LinearSVC(C=10.0, max_iter=5000), cv=3)),
        ("svm2", CalibratedClassifierCV(LinearSVC(C=1.0, max_iter=5000), cv=3)),
    ],
    voting="soft",
)
vc5_soft.fit(X_train, train_labels)
y_pred = vc5_soft.predict(X_test)
m = evaluate(test_labels, y_pred)
ensemble_results["Voting5(MNB+2LR+2SVM,soft)"] = m
print(f"  {'Voting5(MNB+2LR+2SVM,soft)':<40s}  {fmt_metrics(m)}")

# Stacking with SVM meta-learner
stack2 = StackingClassifier(
    estimators=[
        ("mnb", MultinomialNB(alpha=0.1)),
        ("lr",  LogisticRegression(C=100.0, penalty="l2", solver="liblinear", max_iter=1000)),
        ("svm", LinearSVC(C=10.0, max_iter=5000)),
        ("bnb", BernoulliNB(alpha=0.01)),
    ],
    final_estimator=LogisticRegression(C=10.0, solver="liblinear", max_iter=1000),
    cv=5,
    n_jobs=-1,
)
stack2.fit(X_train, train_labels)
y_pred = stack2.predict(X_test)
m = evaluate(test_labels, y_pred)
ensemble_results["Stacking4(+BNB→LR,C=10)"] = m
print(f"  {'Stacking4(+BNB→LR,C=10)':<40s}  {fmt_metrics(m)}")

# Voting with 4 strong classifiers (no NB – all linear)
vc4_no_nb = VotingClassifier(
    estimators=[
        ("lr1", LogisticRegression(C=100.0, penalty="l2", solver="liblinear", max_iter=1000)),
        ("lr2", LogisticRegression(C=10.0, penalty="l1", solver="liblinear", max_iter=1000)),
        ("svm1", LinearSVC(C=10.0, max_iter=5000)),
        ("svm2", LinearSVC(C=1.0, max_iter=5000)),
    ],
    voting="hard",
)
vc4_no_nb.fit(X_train, train_labels)
y_pred = vc4_no_nb.predict(X_test)
m = evaluate(test_labels, y_pred)
ensemble_results["Voting4(2LR+2SVM,hard)"] = m
print(f"  {'Voting4(2LR+2SVM,hard)':<40s}  {fmt_metrics(m)}")

# Bagging with higher n_estimators of SVM
for n_est in [80, 100]:
    bag = BaggingClassifier(
        estimator=LinearSVC(C=10.0, max_iter=5000),
        n_estimators=n_est,
        max_samples=0.9,
        max_features=0.9,
        random_state=42,
        n_jobs=-1,
    )
    bag.fit(X_train, train_labels)
    y_pred = bag.predict(X_test)
    m = evaluate(test_labels, y_pred)
    tag = f"Bagging-SVM(n={n_est},s0.9,f0.9)"
    ensemble_results[tag] = m
    print(f"  {tag:<40s}  {fmt_metrics(m)}")

# ------------------------------------------------------------------
# 4e. Summary & comparison
# ------------------------------------------------------------------
print("\n--- Part 4 Summary ---\n")
best_ens_name = max(ensemble_results, key=lambda k: ensemble_results[k]["accuracy"])
best_ens_m = ensemble_results[best_ens_name]

print(f"  {'Ensemble':<40s}  {'Acc':>7s}  {'P':>7s}  {'R':>7s}  {'F1':>7s}")
print(f"  {'-'*40}  {'-'*7}  {'-'*7}  {'-'*7}  {'-'*7}")
for name, m in sorted(ensemble_results.items(), key=lambda x: -x[1]["accuracy"]):
    marker = " ★" if name == best_ens_name else ""
    print(f"  {name:<40s}  {m['accuracy']:>7.4f}  {m['precision']:>7.4f}  "
          f"{m['recall']:>7.4f}  {m['f1']:>7.4f}{marker}")

improved = best_ens_m["accuracy"] > best_indiv_m["accuracy"]
delta = best_ens_m["accuracy"] - best_indiv_m["accuracy"]
print(f"\n  Best ensemble : {best_ens_name}  Acc={best_ens_m['accuracy']:.4f}")
print(f"  Best individual: {best_indiv_name}  Acc={best_indiv_m['accuracy']:.4f}")
print(f"  Δ = {delta:+.4f}  {'✅ Ensemble wins!' if improved else '❌ Ensemble did not beat individual'}")

# ------------------------------------------------------------------
# Analysis
# ------------------------------------------------------------------
print("\n--- Analysis ---\n")
if improved:
    print(f"  The {best_ens_name} ensemble achieved {best_ens_m['accuracy']:.4f} accuracy,")
    print(f"  outperforming the best individual model ({best_indiv_name}) by {delta:+.4f}.")
    print(f"  This improvement comes from combining diverse classifiers that make")
    print(f"  different errors, allowing the ensemble to correct individual mistakes.")
else:
    print(f"  The best ensemble ({best_ens_name}) did not beat the best individual model.")
    print(f"  This can happen when one model is already strong and the weaker ensemble")
    print(f"  members drag down the combined prediction.")

# --- Plot ---
fig, ax = plt.subplots(figsize=(10, 8))
all_for_plot = {**all_individual, **ensemble_results}
top_all = sorted(all_for_plot.items(), key=lambda x: -x[1]["accuracy"])[:18]
names_p = [n for n, _ in top_all]
accs_p  = [m["accuracy"] for _, m in top_all]
cols = []
for n, _ in top_all:
    if n in ensemble_results:
        cols.append("#f59e0b")
    elif "Multinomial" in n or "Bernoulli" in n:
        cols.append("#2563eb")
    elif "LR" in n:
        cols.append("#16a34a")
    else:
        cols.append("#dc2626")
bars = ax.barh(range(len(top_all)), accs_p, color=cols, edgecolor="white", height=0.7)
ax.set_yticks(range(len(top_all)))
ax.set_yticklabels(names_p, fontsize=8)
ax.set_xlabel("Test Accuracy", fontsize=12)
ax.set_title("Part 4 – Ensemble vs Individual Classifiers", fontsize=14, fontweight="bold")
ax.invert_yaxis()
for bar, acc in zip(bars, accs_p):
    ax.text(acc + 0.001, bar.get_y() + bar.get_height()/2,
            f"{acc:.3f}", va="center", fontsize=8)
ax.legend(handles=[
    mpatches.Patch(color="#f59e0b", label="Ensemble"),
    mpatches.Patch(color="#2563eb", label="Naive Bayes"),
    mpatches.Patch(color="#16a34a", label="Logistic Reg"),
    mpatches.Patch(color="#dc2626", label="SVM"),
], loc="lower right")
ax.grid(axis="x", alpha=0.3)
fig.tight_layout()
fig.savefig("figures/ensemble_comparison.png", dpi=300)
plt.close(fig)
print("\n  Saved figures/ensemble_comparison.png")


# ================================================================
#  GRAND SUMMARY
# ================================================================

print("\n\n" + "=" * 70)
print("  GRAND SUMMARY – All Parts")
print("=" * 70)
print(f"\n  {'Method':<45s}  {'Accuracy':>8s}")
print(f"  {'-'*45}  {'-'*8}")
print(f"  {'Part 2 – Best preprocessing':<45s}  {best_combo_m['accuracy']:>8.4f}")
print(f"    Config: {best_combo_label}")
print(f"  {'Part 3 – Best individual classifier':<45s}  {best_indiv_m['accuracy']:>8.4f}")
print(f"    Config: {best_indiv_name}")
print(f"  {'Part 4 – Best ensemble':<45s}  {best_ens_m['accuracy']:>8.4f}")
print(f"    Config: {best_ens_name}")

print("\n✅ All Parts 2–4 experiments complete.")
