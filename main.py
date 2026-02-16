"""
CSE621 Project 1 – Feature Selection for Text Classification
=============================================================
Dataset : NLTK movie_reviews (1 000 pos + 1 000 neg)
Classifier: Naive Bayes (NLTK)

Feature-selection methods implemented
-------------------------------------
1. Top-N Most Frequent Terms
2. Frequency Filtering (remove top-p% most frequent AND bottom-q% rarest)
3. Mutual Information Ranking (sklearn mutual_info_classif)

Each method is evaluated on test-set accuracy.  Preliminary experiments sweep
hyper-parameters so that the final choices are data-driven.
"""

import warnings, os, json, time
warnings.filterwarnings("ignore")

import nltk
nltk.download("movie_reviews", quiet=True)

from collections import Counter
from nltk.corpus import movie_reviews
from nltk.classify import NaiveBayesClassifier
import nltk.classify.util

import numpy as np
import matplotlib
matplotlib.use("Agg")          # headless backend
import matplotlib.pyplot as plt

from sklearn.feature_selection import mutual_info_classif

# ============================================================
# 0. helpers
# ============================================================

def word_feats(words, allowed=None):
    """Build a feature dict.  If *allowed* is given, keep only those words."""
    if allowed is None:
        return {w: True for w in words}
    return {w: True for w in words if w in allowed}


def accuracy(classifier, testfeats):
    return nltk.classify.util.accuracy(classifier, testfeats)


def train_and_eval(trainfeats, testfeats):
    """Train NB and return accuracy."""
    clf = NaiveBayesClassifier.train(trainfeats)
    return accuracy(clf, testfeats)


# ============================================================
# 1. load & split data
# ============================================================

negids = movie_reviews.fileids("neg")
posids = movie_reviews.fileids("pos")

negcutoff = int(len(negids) * 3 / 4)   # 750 train, 250 test
poscutoff = int(len(posids) * 3 / 4)

train_neg_ids = negids[:negcutoff]
test_neg_ids  = negids[negcutoff:]
train_pos_ids = posids[:poscutoff]
test_pos_ids  = posids[poscutoff:]

print(f"Dataset: {len(negids)} neg + {len(posids)} pos = {len(negids)+len(posids)} docs")
print(f"Split  : {negcutoff+poscutoff} train / {len(test_neg_ids)+len(test_pos_ids)} test")

# raw word lists (for fast iteration later)
train_docs = (
    [(movie_reviews.words(fileids=[f]), "neg") for f in train_neg_ids]
  + [(movie_reviews.words(fileids=[f]), "pos") for f in train_pos_ids]
)
test_docs = (
    [(movie_reviews.words(fileids=[f]), "neg") for f in test_neg_ids]
  + [(movie_reviews.words(fileids=[f]), "pos") for f in test_pos_ids]
)

# ============================================================
# baseline – all features
# ============================================================

def make_feats(docs, allowed=None):
    return [(word_feats(words, allowed), label) for words, label in docs]

baseline_acc = train_and_eval(make_feats(train_docs), make_feats(test_docs))
print(f"\n{'='*60}")
print(f" BASELINE (all features): accuracy = {baseline_acc:.4f}")

# total vocabulary
all_words = Counter()
for words, _ in train_docs:
    all_words.update(words)
vocab_size = len(all_words)
print(f" Vocabulary size (training): {vocab_size}")
print(f"{'='*60}\n")


# ============================================================
# METHOD 1: Top-N Most Frequent Terms
# ============================================================
print("=" * 60)
print(" METHOD 1 – Top-N Most Frequent Terms")
print("=" * 60)
print("""
Selection rule:
  Keep only the N most frequent terms in the training corpus.
  A word's frequency is its total count across ALL training documents.

Justification for sweeping N:
  Very small N → insufficient coverage, loses discriminative rare words.
  Very large  N → practically no filtering, includes noisy rare terms.
  We sweep N over a range and pick the value that maximises accuracy.
""")

N_values = [500, 1000, 2000, 3000, 5000, 7500, 10000, 15000, 20000, 30000, vocab_size]
N_values = sorted(set(n for n in N_values if n <= vocab_size))

freq_results = {}
for N in N_values:
    top_n_words = set(w for w, _ in all_words.most_common(N))
    acc = train_and_eval(make_feats(train_docs, top_n_words),
                         make_feats(test_docs,  top_n_words))
    freq_results[N] = acc
    print(f"  N = {N:>6d}  →  accuracy = {acc:.4f}  (features kept: {N})")

best_N = max(freq_results, key=freq_results.get)
print(f"\n  ★ Best N = {best_N}  →  accuracy = {freq_results[best_N]:.4f}")
print(f"    (baseline accuracy = {baseline_acc:.4f})")
print(f"    Δ = {freq_results[best_N] - baseline_acc:+.4f}\n")


# ============================================================
# METHOD 2: Frequency Filtering (remove extremes)
# ============================================================
print("=" * 60)
print(" METHOD 2 – Frequency Filtering (remove extreme terms)")
print("=" * 60)
print("""
Selection rule:
  Rank all terms by document frequency.  Remove:
    • the top-p %  most  frequent terms (stop-word-like noise), AND
    • the bottom-q % rarest terms        (too sparse to be reliable).
  Keep the middle band.

Justification:
  Extremely frequent terms (e.g., "the", "a") carry little discriminative
  information.  Extremely rare terms appear in too few documents to
  generalise.  We sweep both p and q.
""")

# document frequency (for filtering)
doc_freq = Counter()
for words, _ in train_docs:
    doc_freq.update(set(words))

# sort words by doc-freq (descending)
sorted_by_df = [w for w, _ in doc_freq.most_common()]

filter_results = {}
top_pcts = [0, 1, 2, 5, 10]
bot_pcts = [0, 10, 20, 30, 50]

for p in top_pcts:
    for q in bot_pcts:
        if p == 0 and q == 0:
            continue
        top_cut = int(len(sorted_by_df) * p / 100)
        bot_cut = int(len(sorted_by_df) * q / 100)
        if top_cut + bot_cut >= len(sorted_by_df):
            continue
        kept = set(sorted_by_df[top_cut: len(sorted_by_df) - bot_cut]) if bot_cut > 0 \
               else set(sorted_by_df[top_cut:])
        acc = train_and_eval(make_feats(train_docs, kept),
                             make_feats(test_docs,  kept))
        key = (p, q)
        filter_results[key] = (acc, len(kept))
        print(f"  top-{p:>2d}% / bottom-{q:>2d}%  →  accuracy = {acc:.4f}  "
              f"(features kept: {len(kept):,})")

best_pq = max(filter_results, key=lambda k: filter_results[k][0])
best_filter_acc, best_filter_nfeat = filter_results[best_pq]
print(f"\n  ★ Best filter: remove top-{best_pq[0]}% / bottom-{best_pq[1]}%")
print(f"    accuracy = {best_filter_acc:.4f}  ({best_filter_nfeat:,} features)")
print(f"    (baseline accuracy = {baseline_acc:.4f})")
print(f"    Δ = {best_filter_acc - baseline_acc:+.4f}\n")


# ============================================================
# METHOD 3: Mutual Information Ranking
# ============================================================
print("=" * 60)
print(" METHOD 3 – Mutual Information Feature Selection")
print("=" * 60)
print("""
Selection rule:
  Compute mutual information (MI) between each term and the class label
  using sklearn.feature_selection.mutual_info_classif.
  Rank all terms by MI score and keep the top-K.

Justification:
  MI directly quantifies the statistical dependence between a feature and
  the target.  High-MI features are the most class-discriminative terms.
  We sweep K to find the sweet spot.
""")

# build a binary term-document matrix for MI computation
# (using only training data to avoid leakage)
vocab_list = list(all_words.keys())
word2idx = {w: i for i, w in enumerate(vocab_list)}

print("  Building term-document matrix …")
n_docs = len(train_docs)
n_terms = len(vocab_list)

# sparse-ish approach: list of dicts → dense matrix
X = np.zeros((n_docs, n_terms), dtype=np.float32)
y = np.zeros(n_docs, dtype=np.int32)

for i, (words, label) in enumerate(train_docs):
    for w in set(words):  # binary: present or not
        X[i, word2idx[w]] = 1.0
    y[i] = 1 if label == "pos" else 0

print("  Computing mutual information scores (this may take a minute) …")
t0 = time.time()
mi_scores = mutual_info_classif(X, y, discrete_features=True, random_state=42)
print(f"  Done in {time.time()-t0:.1f}s")

# rank
mi_order = np.argsort(mi_scores)[::-1]  # descending

K_values = [100, 500, 1000, 2000, 3000, 5000, 7500, 10000, 15000, 20000]
K_values = [k for k in K_values if k <= n_terms]

mi_results = {}
for K in K_values:
    top_k_idx = mi_order[:K]
    top_k_words = set(vocab_list[j] for j in top_k_idx)
    acc = train_and_eval(make_feats(train_docs, top_k_words),
                         make_feats(test_docs,  top_k_words))
    mi_results[K] = acc
    print(f"  K = {K:>6d}  →  accuracy = {acc:.4f}  (features kept: {K})")

best_K = max(mi_results, key=mi_results.get)
print(f"\n  ★ Best K = {best_K}  →  accuracy = {mi_results[best_K]:.4f}")
print(f"    (baseline accuracy = {baseline_acc:.4f})")
print(f"    Δ = {mi_results[best_K] - baseline_acc:+.4f}\n")

# top 20 MI words
print("  Top-20 features by MI score:")
for rank, idx in enumerate(mi_order[:20], 1):
    print(f"    {rank:>2d}. {vocab_list[idx]:20s}  MI = {mi_scores[idx]:.6f}")


# ============================================================
# COMPARISON SUMMARY
# ============================================================
print("\n" + "=" * 60)
print(" COMPARISON SUMMARY")
print("=" * 60)

summary_rows = [
    ("Baseline (all features)", baseline_acc, vocab_size),
    (f"Method 1: Top-{best_N} Frequency", freq_results[best_N], best_N),
    (f"Method 2: Filter top-{best_pq[0]}%/bot-{best_pq[1]}%",
     best_filter_acc, best_filter_nfeat),
    (f"Method 3: Top-{best_K} MI", mi_results[best_K], best_K),
]

print(f"  {'Method':<40s}  {'Acc':>7s}  {'#Feats':>8s}  {'Δ vs BL':>8s}")
print(f"  {'-'*40}  {'-'*7}  {'-'*8}  {'-'*8}")
for name, acc, nf in summary_rows:
    delta = acc - baseline_acc
    print(f"  {name:<40s}  {acc:>7.4f}  {nf:>8,}  {delta:>+8.4f}")


# ============================================================
# PLOTS
# ============================================================

os.makedirs("figures", exist_ok=True)

# --- Plot 1: Top-N Frequency sweep ---
fig, ax = plt.subplots(figsize=(8, 5))
ns = sorted(freq_results.keys())
accs = [freq_results[n] for n in ns]
ax.plot(ns, accs, "o-", color="#2563eb", linewidth=2, markersize=6)
ax.axhline(baseline_acc, ls="--", color="gray", label=f"Baseline ({baseline_acc:.4f})")
ax.set_xlabel("N (number of most-frequent features kept)", fontsize=12)
ax.set_ylabel("Test Accuracy", fontsize=12)
ax.set_title("Method 1 – Top-N Most Frequent Terms", fontsize=14, fontweight="bold")
ax.legend()
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig("figures/method1_topN.png", dpi=300)
plt.close(fig)
print("\n  Saved figures/method1_topN.png")

# --- Plot 2: Frequency Filtering heat-map ---
# Build a matrix (rows = top_pcts, cols = bot_pcts)
acc_matrix = np.full((len(top_pcts), len(bot_pcts)), np.nan)
for i, p in enumerate(top_pcts):
    for j, q in enumerate(bot_pcts):
        if (p, q) in filter_results:
            acc_matrix[i, j] = filter_results[(p, q)][0]

fig, ax = plt.subplots(figsize=(7, 5))
im = ax.imshow(acc_matrix, cmap="RdYlGn", aspect="auto",
               vmin=np.nanmin(acc_matrix) - 0.005,
               vmax=np.nanmax(acc_matrix) + 0.005)
ax.set_xticks(range(len(bot_pcts)))
ax.set_xticklabels([f"{q}%" for q in bot_pcts])
ax.set_yticks(range(len(top_pcts)))
ax.set_yticklabels([f"{p}%" for p in top_pcts])
ax.set_xlabel("Bottom % removed (rare terms)", fontsize=12)
ax.set_ylabel("Top % removed (frequent terms)", fontsize=12)
ax.set_title("Method 2 – Frequency Filtering Accuracy", fontsize=14, fontweight="bold")
for i in range(len(top_pcts)):
    for j in range(len(bot_pcts)):
        v = acc_matrix[i, j]
        if not np.isnan(v):
            ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=9,
                    color="black")
fig.colorbar(im, label="Accuracy")
fig.tight_layout()
fig.savefig("figures/method2_filter.png", dpi=300)
plt.close(fig)
print("  Saved figures/method2_filter.png")

# --- Plot 3: MI sweep ---
fig, ax = plt.subplots(figsize=(8, 5))
ks = sorted(mi_results.keys())
accs_mi = [mi_results[k] for k in ks]
ax.plot(ks, accs_mi, "s-", color="#dc2626", linewidth=2, markersize=6)
ax.axhline(baseline_acc, ls="--", color="gray", label=f"Baseline ({baseline_acc:.4f})")
ax.set_xlabel("K (number of top-MI features kept)", fontsize=12)
ax.set_ylabel("Test Accuracy", fontsize=12)
ax.set_title("Method 3 – Mutual Information Feature Selection", fontsize=14, fontweight="bold")
ax.legend()
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig("figures/method3_MI.png", dpi=300)
plt.close(fig)
print("  Saved figures/method3_MI.png")

# --- Plot 4: Combined comparison ---
fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(ns, [freq_results[n] for n in ns], "o-", label="Method 1: Top-N Freq",
        color="#2563eb", linewidth=2, markersize=5)
ax.plot(ks, [mi_results[k] for k in ks], "s-", label="Method 3: Top-K MI",
        color="#dc2626", linewidth=2, markersize=5)
ax.axhline(baseline_acc, ls="--", color="gray", label=f"Baseline ({baseline_acc:.4f})")
ax.axhline(best_filter_acc, ls=":", color="#16a34a",
           label=f"Method 2 best ({best_filter_acc:.4f})")
ax.set_xlabel("Number of Features Kept", fontsize=12)
ax.set_ylabel("Test Accuracy", fontsize=12)
ax.set_title("Feature Selection Methods Comparison", fontsize=14, fontweight="bold")
ax.legend(loc="lower right")
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig("figures/comparison.png", dpi=300)
plt.close(fig)
print("  Saved figures/comparison.png")

print("\n✅ All experiments complete.")