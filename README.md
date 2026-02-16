```
(CSE621_project1) root@3a00f0d2bf79:~/shang/CSE621_project1# python main.py 
Dataset: 1000 neg + 1000 pos = 2000 docs
Split  : 1500 train / 500 test

============================================================
 BASELINE (all features): accuracy = 0.7280
 Vocabulary size (training): 35410
============================================================

============================================================
 METHOD 1 – Top-N Most Frequent Terms
============================================================

Selection rule:
  Keep only the N most frequent terms in the training corpus.
  A word's frequency is its total count across ALL training documents.

Justification for sweeping N:
  Very small N → insufficient coverage, loses discriminative rare words.
  Very large  N → practically no filtering, includes noisy rare terms.
  We sweep N over a range and pick the value that maximises accuracy.

  N =    500  →  accuracy = 0.6380  (features kept: 500)
  N =   1000  →  accuracy = 0.6440  (features kept: 1000)
  N =   2000  →  accuracy = 0.6700  (features kept: 2000)
  N =   3000  →  accuracy = 0.6880  (features kept: 3000)
  N =   5000  →  accuracy = 0.7020  (features kept: 5000)
  N =   7500  →  accuracy = 0.7020  (features kept: 7500)
  N =  10000  →  accuracy = 0.7080  (features kept: 10000)
  N =  15000  →  accuracy = 0.7160  (features kept: 15000)
  N =  20000  →  accuracy = 0.7320  (features kept: 20000)
  N =  30000  →  accuracy = 0.7440  (features kept: 30000)
  N =  35410  →  accuracy = 0.7280  (features kept: 35410)

  ★ Best N = 30000  →  accuracy = 0.7440
    (baseline accuracy = 0.7280)
    Δ = +0.0160

============================================================
 METHOD 2 – Frequency Filtering (remove extreme terms)
============================================================

Selection rule:
  Rank all terms by document frequency.  Remove:
    • the top-p %  most  frequent terms (stop-word-like noise), AND
    • the bottom-q % rarest terms        (too sparse to be reliable).
  Keep the middle band.

Justification:
  Extremely frequent terms (e.g., "the", "a") carry little discriminative
  information.  Extremely rare terms appear in too few documents to
  generalise.  We sweep both p and q.

  top- 0% / bottom-10%  →  accuracy = 0.7360  (features kept: 31,869)
  top- 0% / bottom-20%  →  accuracy = 0.7480  (features kept: 28,328)
  top- 0% / bottom-30%  →  accuracy = 0.7320  (features kept: 24,787)
  top- 0% / bottom-50%  →  accuracy = 0.7240  (features kept: 17,705)
  top- 1% / bottom- 0%  →  accuracy = 0.7280  (features kept: 35,056)
  top- 1% / bottom-10%  →  accuracy = 0.7340  (features kept: 31,515)
  top- 1% / bottom-20%  →  accuracy = 0.7420  (features kept: 27,974)
  top- 1% / bottom-30%  →  accuracy = 0.7400  (features kept: 24,433)
  top- 1% / bottom-50%  →  accuracy = 0.7260  (features kept: 17,351)
  top- 2% / bottom- 0%  →  accuracy = 0.7220  (features kept: 34,702)
  top- 2% / bottom-10%  →  accuracy = 0.7460  (features kept: 31,161)
  top- 2% / bottom-20%  →  accuracy = 0.7560  (features kept: 27,620)
  top- 2% / bottom-30%  →  accuracy = 0.7460  (features kept: 24,079)
  top- 2% / bottom-50%  →  accuracy = 0.7400  (features kept: 16,997)
  top- 5% / bottom- 0%  →  accuracy = 0.7200  (features kept: 33,640)
  top- 5% / bottom-10%  →  accuracy = 0.7400  (features kept: 30,099)
  top- 5% / bottom-20%  →  accuracy = 0.7500  (features kept: 26,558)
  top- 5% / bottom-30%  →  accuracy = 0.7360  (features kept: 23,017)
  top- 5% / bottom-50%  →  accuracy = 0.7280  (features kept: 15,935)
  top-10% / bottom- 0%  →  accuracy = 0.6860  (features kept: 31,869)
  top-10% / bottom-10%  →  accuracy = 0.6940  (features kept: 28,328)
  top-10% / bottom-20%  →  accuracy = 0.7080  (features kept: 24,787)
  top-10% / bottom-30%  →  accuracy = 0.7020  (features kept: 21,246)
  top-10% / bottom-50%  →  accuracy = 0.7060  (features kept: 14,164)

  ★ Best filter: remove top-2% / bottom-20%
    accuracy = 0.7560  (27,620 features)
    (baseline accuracy = 0.7280)
    Δ = +0.0280

============================================================
 METHOD 3 – Mutual Information Feature Selection
============================================================

Selection rule:
  Compute mutual information (MI) between each term and the class label
  using sklearn.feature_selection.mutual_info_classif.
  Rank all terms by MI score and keep the top-K.

Justification:
  MI directly quantifies the statistical dependence between a feature and
  the target.  High-MI features are the most class-discriminative terms.
  We sweep K to find the sweet spot.

  Building term-document matrix …
  Computing mutual information scores (this may take a minute) …
  Done in 11.3s
  K =    100  →  accuracy = 0.8220  (features kept: 100)
  K =    500  →  accuracy = 0.7620  (features kept: 500)
  K =   1000  →  accuracy = 0.7620  (features kept: 1000)
  K =   2000  →  accuracy = 0.7520  (features kept: 2000)
  K =   3000  →  accuracy = 0.7400  (features kept: 3000)
  K =   5000  →  accuracy = 0.7260  (features kept: 5000)
  K =   7500  →  accuracy = 0.7280  (features kept: 7500)
  K =  10000  →  accuracy = 0.7400  (features kept: 10000)
  K =  15000  →  accuracy = 0.7420  (features kept: 15000)
  K =  20000  →  accuracy = 0.7300  (features kept: 20000)

  ★ Best K = 100  →  accuracy = 0.8220
    (baseline accuracy = 0.7280)
    Δ = +0.0940

  Top-20 features by MI score:
     1. bad                   MI = 0.032236
     2. worst                 MI = 0.027058
     3. boring                MI = 0.021345
     4. stupid                MI = 0.019501
     5. mess                  MI = 0.017236
     6. wasted                MI = 0.017087
     7. awful                 MI = 0.016945
     8. outstanding           MI = 0.015984
     9. perfect               MI = 0.014614
    10. life                  MI = 0.014349
    11. ridiculous            MI = 0.014312
    12. waste                 MI = 0.014312
    13. poorly                MI = 0.013509
    14. supposed              MI = 0.013477
    15. memorable             MI = 0.012638
    16. great                 MI = 0.012615
    17. script                MI = 0.012307
    18. wonderfully           MI = 0.012219
    19. brilliant             MI = 0.011939
    20. worse                 MI = 0.011920

============================================================
 COMPARISON SUMMARY
============================================================
  Method                                        Acc    #Feats   Δ vs BL
  ----------------------------------------  -------  --------  --------
  Baseline (all features)                    0.7280    35,410   +0.0000
  Method 1: Top-30000 Frequency              0.7440    30,000   +0.0160
  Method 2: Filter top-2%/bot-20%            0.7560    27,620   +0.0280
  Method 3: Top-100 MI                       0.8220       100   +0.0940

  Saved figures/method1_topN.png
  Saved figures/method2_filter.png
  Saved figures/method3_MI.png
  Saved figures/comparison.png

✅ All experiments complete.

```











```

(CSE621_project1) root@3a00f0d2bf79:~/shang/CSE621_project1# python pipeline.py 
Dataset: 1000 neg + 1000 pos = 2000 docs
Split  : 1500 train / 500 test

======================================================================
  PART 2 – Text Preprocessing Experiments
======================================================================

--- 2a. Individual toggle impact (one-at-a-time) ---

  TF-IDF=OFF                 Acc=0.8160  P=0.8347  R=0.7880  F1=0.8107
  TF-IDF=ON                  Acc=0.8160  P=0.8762  R=0.7360  F1=0.8000

  StopWords=OFF              Acc=0.8160  P=0.8347  R=0.7880  F1=0.8107
  StopWords=ON               Acc=0.7960  P=0.8162  R=0.7640  F1=0.7893

  Stemming=OFF               Acc=0.8160  P=0.8347  R=0.7880  F1=0.8107
  Stemming=ON                Acc=0.7980  P=0.8016  R=0.7920  F1=0.7968

  Bigrams=OFF                Acc=0.8160  P=0.8347  R=0.7880  F1=0.8107
  Bigrams=ON                 Acc=0.8180  P=0.7809  R=0.8840  F1=0.8293

--- 2b. Full factorial grid (16 combos, MNB alpha=1) ---

  Config                                             Acc        P        R       F1     #Feat
  -------------------------------------------------------------------------------------------
  TF-IDF=OFF | StopWords=OFF | Stemming=OFF | Bigrams=OFF   0.8160   0.8347   0.7880   0.8107    35,305
  TF-IDF=OFF | StopWords=OFF | Stemming=OFF | Bigrams=ON   0.8180   0.7809   0.8840   0.8293   434,236
  TF-IDF=OFF | StopWords=OFF | Stemming=ON | Bigrams=OFF   0.7980   0.8016   0.7920   0.7968    32,242
  TF-IDF=OFF | StopWords=OFF | Stemming=ON | Bigrams=ON   0.8000   0.7660   0.8640   0.8120   372,421
  TF-IDF=OFF | StopWords=ON | Stemming=OFF | Bigrams=OFF   0.7960   0.8162   0.7640   0.7893    35,002
  TF-IDF=OFF | StopWords=ON | Stemming=OFF | Bigrams=ON   0.7980   0.7811   0.8280   0.8039   415,645
  TF-IDF=OFF | StopWords=ON | Stemming=ON | Bigrams=OFF   0.7960   0.8058   0.7800   0.7927    32,026
  TF-IDF=OFF | StopWords=ON | Stemming=ON | Bigrams=ON   0.7960   0.7681   0.8480   0.8061   367,903
  TF-IDF=ON | StopWords=OFF | Stemming=OFF | Bigrams=OFF   0.8160   0.8762   0.7360   0.8000    35,305
  TF-IDF=ON | StopWords=OFF | Stemming=OFF | Bigrams=ON   0.8240   0.8045   0.8560   0.8295   434,236
  TF-IDF=ON | StopWords=OFF | Stemming=ON | Bigrams=OFF   0.8100   0.8444   0.7600   0.8000    32,242
  TF-IDF=ON | StopWords=OFF | Stemming=ON | Bigrams=ON   0.8260   0.7900   0.8880   0.8362   372,421
  TF-IDF=ON | StopWords=ON | Stemming=OFF | Bigrams=OFF   0.8080   0.8438   0.7560   0.7975    35,002
  TF-IDF=ON | StopWords=ON | Stemming=OFF | Bigrams=ON   0.8020   0.7984   0.8080   0.8032   415,645
  TF-IDF=ON | StopWords=ON | Stemming=ON | Bigrams=OFF   0.8060   0.8283   0.7720   0.7992    32,026
  TF-IDF=ON | StopWords=ON | Stemming=ON | Bigrams=ON   0.8240   0.8000   0.8640   0.8308   367,903

  ★ Best preprocessing: TF-IDF=ON | StopWords=OFF | Stemming=ON | Bigrams=ON
    Acc=0.8260  P=0.7900  R=0.8880  F1=0.8362

  Saved figures/preprocessing_comparison.png


======================================================================
  PART 3 – Classification Models & Hyperparameter Exploration
======================================================================

  Using best preprocessing: TF-IDF=ON | StopWords=OFF | Stemming=ON | Bigrams=ON

  Feature matrix: 1500 train × 372421 features

--- 3a. Naive Bayes ---

  MultinomialNB(α=0.01)           Acc=0.8200  P=0.8175  R=0.8240  F1=0.8207
  MultinomialNB(α=0.1)            Acc=0.8320  P=0.8320  R=0.8320  F1=0.8320
  MultinomialNB(α=0.5)            Acc=0.8300  P=0.7978  R=0.8840  F1=0.8387
  MultinomialNB(α=1.0)            Acc=0.8260  P=0.7900  R=0.8880  F1=0.8362
  MultinomialNB(α=2.0)            Acc=0.8140  P=0.7643  R=0.9080  F1=0.8300

  BernoulliNB(α=0.01)             Acc=0.8320  P=0.8517  R=0.8040  F1=0.8272
  BernoulliNB(α=0.1)              Acc=0.8240  P=0.8894  R=0.7400  F1=0.8079
  BernoulliNB(α=0.5)              Acc=0.8000  P=0.9412  R=0.6400  F1=0.7619
  BernoulliNB(α=1.0)              Acc=0.7660  P=0.9586  R=0.5560  F1=0.7038
  BernoulliNB(α=2.0)              Acc=0.7340  P=0.9606  R=0.4880  F1=0.6472

--- 3b. Logistic Regression ---

  LR(pen=l1, C=0.01)              Acc=0.5000  P=0.0000  R=0.0000  F1=0.0000
  LR(pen=l1, C=0.1)               Acc=0.5000  P=0.0000  R=0.0000  F1=0.0000
  LR(pen=l1, C=1.0)               Acc=0.7040  P=0.6614  R=0.8360  F1=0.7385
  LR(pen=l1, C=10.0)              Acc=0.8280  P=0.7929  R=0.8880  F1=0.8377
  LR(pen=l1, C=100.0)             Acc=0.8240  P=0.7935  R=0.8760  F1=0.8327

  LR(pen=l2, C=0.01)              Acc=0.6800  P=0.6203  R=0.9280  F1=0.7436
  LR(pen=l2, C=0.1)               Acc=0.7220  P=0.6796  R=0.8400  F1=0.7513
  LR(pen=l2, C=1.0)               Acc=0.7900  P=0.7474  R=0.8760  F1=0.8066
  LR(pen=l2, C=10.0)              Acc=0.8440  P=0.8116  R=0.8960  F1=0.8517
  LR(pen=l2, C=100.0)             Acc=0.8580  P=0.8231  R=0.9120  F1=0.8653

--- 3c. SVM ---

  LinearSVC(C=0.01)               Acc=0.7220  P=0.6785  R=0.8440  F1=0.7522
  LinearSVC(C=0.1)                Acc=0.7880  P=0.7449  R=0.8760  F1=0.8051
  LinearSVC(C=1.0)                Acc=0.8540  P=0.8195  R=0.9080  F1=0.8615
  LinearSVC(C=10.0)               Acc=0.8660  P=0.8376  R=0.9080  F1=0.8714

  SVC(rbf, C=0.1)                 Acc=0.7180  P=0.6847  R=0.8080  F1=0.7413
  SVC(rbf, C=1.0)                 Acc=0.8020  P=0.7668  R=0.8680  F1=0.8143
  SVC(rbf, C=10.0)                Acc=0.8300  P=0.8000  R=0.8800  F1=0.8381

--- Part 3 Summary ---

  Model                                    Acc        P        R       F1
  -----------------------------------  -------  -------  -------  -------
  LinearSVC(C=10.0)                     0.8660   0.8376   0.9080   0.8714 ★
  LR(pen=l2, C=100.0)                   0.8580   0.8231   0.9120   0.8653
  LinearSVC(C=1.0)                      0.8540   0.8195   0.9080   0.8615
  LR(pen=l2, C=10.0)                    0.8440   0.8116   0.8960   0.8517
  MultinomialNB(α=0.1)                  0.8320   0.8320   0.8320   0.8320
  BernoulliNB(α=0.01)                   0.8320   0.8517   0.8040   0.8272
  MultinomialNB(α=0.5)                  0.8300   0.7978   0.8840   0.8387
  SVC(rbf, C=10.0)                      0.8300   0.8000   0.8800   0.8381
  LR(pen=l1, C=10.0)                    0.8280   0.7929   0.8880   0.8377
  MultinomialNB(α=1.0)                  0.8260   0.7900   0.8880   0.8362
  BernoulliNB(α=0.1)                    0.8240   0.8894   0.7400   0.8079
  LR(pen=l1, C=100.0)                   0.8240   0.7935   0.8760   0.8327
  MultinomialNB(α=0.01)                 0.8200   0.8175   0.8240   0.8207
  MultinomialNB(α=2.0)                  0.8140   0.7643   0.9080   0.8300
  SVC(rbf, C=1.0)                       0.8020   0.7668   0.8680   0.8143
  BernoulliNB(α=0.5)                    0.8000   0.9412   0.6400   0.7619
  LR(pen=l2, C=1.0)                     0.7900   0.7474   0.8760   0.8066
  LinearSVC(C=0.1)                      0.7880   0.7449   0.8760   0.8051
  BernoulliNB(α=1.0)                    0.7660   0.9586   0.5560   0.7038
  BernoulliNB(α=2.0)                    0.7340   0.9606   0.4880   0.6472
  LR(pen=l2, C=0.1)                     0.7220   0.6796   0.8400   0.7513
  LinearSVC(C=0.01)                     0.7220   0.6785   0.8440   0.7522
  SVC(rbf, C=0.1)                       0.7180   0.6847   0.8080   0.7413
  LR(pen=l1, C=1.0)                     0.7040   0.6614   0.8360   0.7385
  LR(pen=l2, C=0.01)                    0.6800   0.6203   0.9280   0.7436
  LR(pen=l1, C=0.01)                    0.5000   0.0000   0.0000   0.0000
  LR(pen=l1, C=0.1)                     0.5000   0.0000   0.0000   0.0000

  ★ Best individual: LinearSVC(C=10.0)  Acc=0.8660

  Saved figures/classifiers_comparison.png


======================================================================
  PART 4 – Ensemble Methods
======================================================================

  Best individual baseline: LinearSVC(C=10.0)  Acc=0.8660

--- 4a. Voting Ensemble ---

  Combines the three best individual classifiers via majority vote.
  Soft voting uses calibrated probabilities; hard voting uses class labels.

  Voting(MNB+LR+SVM, soft)                  Acc=0.8520  P=0.8308  R=0.8840  F1=0.8566
  Voting(MNB+LR+SVM, hard)                  Acc=0.8640  P=0.8346  R=0.9080  F1=0.8697

--- 4b. Bagging ---

  Bagging with LinearSVC as base estimator to reduce variance.

  Bagging-SVM(n=10)                         Acc=0.8460  P=0.8264  R=0.8760  F1=0.8505
  Bagging-SVM(n=20)                         Acc=0.8540  P=0.8365  R=0.8800  F1=0.8577
  Bagging-SVM(n=30)                         Acc=0.8420  P=0.8155  R=0.8840  F1=0.8484
  Bagging-SVM(n=50)                         Acc=0.8440  P=0.8116  R=0.8960  F1=0.8517
  Bagging-LR(n=10)                          Acc=0.8420  P=0.8155  R=0.8840  F1=0.8484
  Bagging-LR(n=30)                          Acc=0.8380  P=0.8007  R=0.9000  F1=0.8475
  Bagging-LR(n=50)                          Acc=0.8360  P=0.8000  R=0.8960  F1=0.8453

--- 4c. Boosting ---

  GradientBoosting requires dense input. We use a reduced-feature
  vectorizer (max_features=10000) to keep training time manageable.

  GBM(n=100,d=3,10Kf)                       Acc=0.8060  P=0.7802  R=0.8520  F1=0.8145
  GBM(n=100,d=5,10Kf)                       Acc=0.8020  P=0.7849  R=0.8320  F1=0.8078
  GBM(n=200,d=3,10Kf)                       Acc=0.8240  P=0.8045  R=0.8560  F1=0.8295
  GBM(n=200,d=5,10Kf)                       Acc=0.8180  P=0.8069  R=0.8360  F1=0.8212
  GBM(n=300,d=3,10Kf)                       Acc=0.8160  P=0.7904  R=0.8600  F1=0.8238
  GBM(n=300,d=5,10Kf)                       Acc=0.8160  P=0.8062  R=0.8320  F1=0.8189

  AdaBoost(n=50,lr=0.5)                     Acc=0.7360  P=0.6777  R=0.9000  F1=0.7732
  AdaBoost(n=50,lr=1.0)                     Acc=0.7460  P=0.6965  R=0.8720  F1=0.7744
  AdaBoost(n=100,lr=0.5)                    Acc=0.7520  P=0.7158  R=0.8360  F1=0.7712
  AdaBoost(n=100,lr=1.0)                    Acc=0.7660  P=0.7418  R=0.8160  F1=0.7771
  AdaBoost(n=200,lr=0.5)                    Acc=0.7840  P=0.7465  R=0.8600  F1=0.7993
  AdaBoost(n=200,lr=1.0)                    Acc=0.7960  P=0.7846  R=0.8160  F1=0.8000
  AdaBoost(n=300,lr=0.5)                    Acc=0.8120  P=0.7786  R=0.8720  F1=0.8226
  AdaBoost(n=300,lr=1.0)                    Acc=0.8080  P=0.7810  R=0.8560  F1=0.8168

--- 4d. Stacking Ensemble ---

  Uses NB, LR, SVM as base learners; LR as meta-learner.

  Stacking(MNB+LR+SVM→LR)                   Acc=0.8600  P=0.8383  R=0.8920  F1=0.8643

--- 4e. Iterative Ensemble Improvement ---

  Goal: beat best individual (LinearSVC C=10 at 0.8660).
  Strategy: expand diversity – 5-model voting, stacking variants.

  Voting5(MNB+2LR+2SVM,hard)                Acc=0.8580  P=0.8231  R=0.9120  F1=0.8653
  Voting5(MNB+2LR+2SVM,soft)                Acc=0.8540  P=0.8218  R=0.9040  F1=0.8610
  Stacking4(+BNB→LR,C=10)                   Acc=0.8680  P=0.8594  R=0.8800  F1=0.8696
  Voting4(2LR+2SVM,hard)                    Acc=0.8620  P=0.8291  R=0.9120  F1=0.8686
  Bagging-SVM(n=80,s0.9,f0.9)               Acc=0.8520  P=0.8165  R=0.9080  F1=0.8598
  Bagging-SVM(n=100,s0.9,f0.9)              Acc=0.8480  P=0.8129  R=0.9040  F1=0.8561

--- Part 4 Summary ---

  Ensemble                                      Acc        P        R       F1
  ----------------------------------------  -------  -------  -------  -------
  Stacking4(+BNB→LR,C=10)                    0.8680   0.8594   0.8800   0.8696 ★
  Voting(MNB+LR+SVM, hard)                   0.8640   0.8346   0.9080   0.8697
  Voting4(2LR+2SVM,hard)                     0.8620   0.8291   0.9120   0.8686
  Stacking(MNB+LR+SVM→LR)                    0.8600   0.8383   0.8920   0.8643
  Voting5(MNB+2LR+2SVM,hard)                 0.8580   0.8231   0.9120   0.8653
  Bagging-SVM(n=20)                          0.8540   0.8365   0.8800   0.8577
  Voting5(MNB+2LR+2SVM,soft)                 0.8540   0.8218   0.9040   0.8610
  Voting(MNB+LR+SVM, soft)                   0.8520   0.8308   0.8840   0.8566
  Bagging-SVM(n=80,s0.9,f0.9)                0.8520   0.8165   0.9080   0.8598
  Bagging-SVM(n=100,s0.9,f0.9)               0.8480   0.8129   0.9040   0.8561
  Bagging-SVM(n=10)                          0.8460   0.8264   0.8760   0.8505
  Bagging-SVM(n=50)                          0.8440   0.8116   0.8960   0.8517
  Bagging-SVM(n=30)                          0.8420   0.8155   0.8840   0.8484
  Bagging-LR(n=10)                           0.8420   0.8155   0.8840   0.8484
  Bagging-LR(n=30)                           0.8380   0.8007   0.9000   0.8475
  Bagging-LR(n=50)                           0.8360   0.8000   0.8960   0.8453
  GBM(n=200,d=3,10Kf)                        0.8240   0.8045   0.8560   0.8295
  GBM(n=200,d=5,10Kf)                        0.8180   0.8069   0.8360   0.8212
  GBM(n=300,d=3,10Kf)                        0.8160   0.7904   0.8600   0.8238
  GBM(n=300,d=5,10Kf)                        0.8160   0.8062   0.8320   0.8189
  AdaBoost(n=300,lr=0.5)                     0.8120   0.7786   0.8720   0.8226
  AdaBoost(n=300,lr=1.0)                     0.8080   0.7810   0.8560   0.8168
  GBM(n=100,d=3,10Kf)                        0.8060   0.7802   0.8520   0.8145
  GBM(n=100,d=5,10Kf)                        0.8020   0.7849   0.8320   0.8078
  AdaBoost(n=200,lr=1.0)                     0.7960   0.7846   0.8160   0.8000
  AdaBoost(n=200,lr=0.5)                     0.7840   0.7465   0.8600   0.7993
  AdaBoost(n=100,lr=1.0)                     0.7660   0.7418   0.8160   0.7771
  AdaBoost(n=100,lr=0.5)                     0.7520   0.7158   0.8360   0.7712
  AdaBoost(n=50,lr=1.0)                      0.7460   0.6965   0.8720   0.7744
  AdaBoost(n=50,lr=0.5)                      0.7360   0.6777   0.9000   0.7732

  Best ensemble : Stacking4(+BNB→LR,C=10)  Acc=0.8680
  Best individual: LinearSVC(C=10.0)  Acc=0.8660
  Δ = +0.0020  ✅ Ensemble wins!

--- Analysis ---

  The Stacking4(+BNB→LR,C=10) ensemble achieved 0.8680 accuracy,
  outperforming the best individual model (LinearSVC(C=10.0)) by +0.0020.
  This improvement comes from combining diverse classifiers that make
  different errors, allowing the ensemble to correct individual mistakes.

  Saved figures/ensemble_comparison.png


======================================================================
  GRAND SUMMARY – All Parts
======================================================================

  Method                                         Accuracy
  ---------------------------------------------  --------
  Part 2 – Best preprocessing                      0.8260
    Config: TF-IDF=ON | StopWords=OFF | Stemming=ON | Bigrams=ON
  Part 3 – Best individual classifier              0.8660
    Config: LinearSVC(C=10.0)
  Part 4 – Best ensemble                           0.8680
    Config: Stacking4(+BNB→LR,C=10)

✅ All Parts 2–4 experiments complete.

```