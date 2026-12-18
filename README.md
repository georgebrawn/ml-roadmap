# ML Learning Roadmap

A structured, hands-on repository tracking my progress learning machine learning and coding from scratch, aimed at mathematical modelling and research across **quantitative finance**, **neuroscience**, and **AI research**.

## Goals
- Build working intuition across core ML model families before diving into deep derivations.
- Connect the coding back to probability, statistics, and optimisation theory.
- Implement foundational algorithms from scratch in plain Python/NumPy.
- Finish with an end-to-end project on messy, real-world data (not a pre-cleaned competition CSV).

## Roadmap

### Step 0: Setup
- [x] Create GitHub repository (`ml-roadmap`)
- [x] Set up Git and Python `.venv` in VS Code
- [x] Run first Python test script and push to GitHub

### Phase 1: Explore the Map 
- [x] **1.1 Tabular classification:** Logistic Regression vs Random Forest vs XGBoost
- [ ] **1.2 Image classification:** Small CNN tutorial
- [ ] **1.3 Compression & reconstruction:** Autoencoder
- [ ] **1.4 Sequences / time series:** Pre-transformer RNN or LSTM
- [ ] **1.5 RL & modern AI:** Gymnasium loop + compare LLM vs Jev on classification

### Phase 2: Lock In the Maths - payment fraud framing
- [ ] **2.1 Refresh:** hypothesis testing, binomial distribution, Bayes' theorem, covariance, convexity
- [ ] **2.2 Objectives:** connect MLE, MAP, and cross-entropy loss
- [ ] **2.3 By hand:** work through regularised logistic regression
- [ ] **2.4 Tree ensembles:** bagging (Random Forest + variance limit) and deriving XGBoost

### Phase 3: Build From Scratch 
- [ ] **3.1 Implementation:** build XGBoost or a basic MLP in plain Python/NumPy
- [ ] **3.2 Close gaps:** revisit any theory that broke during debugging

### Phase 4: Real-World Project 
- [ ] **4.1 Choose data:** pick a raw, non-Kaggle dataset (quant, neuroscience, or AI research)
- [ ] **4.2 Pipeline:** clean data, engineer features, eliminate timing/leakage bugs, structure code
- [ ] **4.3 Evaluation:** benchmark against a simple baseline and document what broke

## Progress Log
- **1.1:** 
Logistic Regression | Accuracy: 0.982 | Time (ms): 19.0
Random Forest       | Accuracy: 0.956 | Time (ms): 390.9
XGBoost             | Accuracy: 0.956 | Time (ms): 502.5
- **2.2:**