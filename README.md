# Learning Arithmetic with a Small Language Model via Reinforcement Learning

This repository contains a PyTorch implementation of a lightweight **Decoder-only Transformer** trained from scratch to perform 3-digit arithmetic (addition and subtraction). The project investigates the efficacy of **Reinforcement Learning (REINFORCE)** in enhancing the reasoning capabilities of small-scale language models (0.8M - 3M parameters) where standard Supervised Fine-Tuning (SFT) often fails.

## 1. Project Overview

Large Language Models (LLMs) often struggle with precise arithmetic calculations due to their reliance on next-token prediction probabilities rather than formal logic. This project explores whether a **"High Stakes" RL strategy** can force a small, randomly initialized model to learn the strict rules of calculation without any pre-trained weights (e.g., GPT-2/BERT).

### Core Objectives
* **From Scratch:** No pre-trained checkpoints; the model learns number syntax and logic purely from data.
* **Model Capacity Analysis:** Comparing the performance of a **0.8M parameter** model vs. a **3M parameter** model.
* **RL Fine-Tuning:** Implementing the **REINFORCE** algorithm (Policy Gradient) to correct errors left behind by supervised learning.

## 2. Methodology

### 2.1 Architecture
* **Type:** Decoder-only Transformer (GPT-style).
* **Tokenizer:** Custom character-level tokenizer (Vocab: `0-9`, `+`, `-`, `=`, `pad`, `eos`).
* **Input:** Sequences of the form `"123+456=579"`.

### 2.2 Training Pipeline
The training process consists of two distinct phases:

1.  **Phase I: Supervised Fine-Tuning (SFT)**
    * **Objective:** Minimize Cross-Entropy Loss.
    * **Outcome:** The model learns the *syntax* of arithmetic (e.g., "digits followed by an operator") but struggles with the *logic* (calculation accuracy), often hallucinating plausible-looking but incorrect answers.

2.  **Phase II: Reinforcement Learning (RL)**
    * **Algorithm:** REINFORCE (Policy Gradient).
    * **Reward Signal:** Strict Binary Reward.
        * **+1:** Exact mathematical match.
        * **-1:** Incorrect answer.
    * **Process:** The model generates complete equations. We compute the gradient of the log-probability of the generated sequence weighted by the reward, effectively pushing the model's distribution toward mathematically correct sequences.

## 3. Experimental Results

We evaluated the impact of RL on two model sizes. The results demonstrate a **"Capacity Threshold"**: RL is critical for smaller models but yields diminishing returns as model capacity increases.

### Scenario A: Small Model (0.8M Parameters)
*The small model struggled to learn purely via SFT. The RL phase provided a significant boost in accuracy.*

| Metric | Accuracy (SFT Only) | Accuracy (After RL) | Improvement |
| :--- | :--- | :--- | :--- |
| **Addition** | 37.8% | **51.3%** | +13.5% |
| **Subtraction** | 42.6% | **53.0%** | +10.4% |

### Scenario B: Larger Model (3M Parameters)
*The larger model had sufficient capacity to "memorize" the arithmetic rules during the SFT phase, rendering RL less critical.*

| Metric | Accuracy (SFT Only) | Accuracy (After RL) | Improvement |
| :--- | :--- | :--- | :--- |
| **Addition** | 95.3% | **98.4%** | +3.1% |
| **Subtraction** | 90.9% | **94.4%** | +3.5% |

### Key Insight
A "Partial Credit" reward system (giving small rewards for close answers) failed. The agent found a local optimum where it guessed statistically probable numbers rather than calculating. Only the **Strict Binary Reward** forced the model to learn the calculation logic.

## 4. Usage

### Prerequisites
* Python 3.x
* PyTorch (CUDA recommended)
* NumPy

### Installation
```bash
git clone [https://github.com/Ramzy70/Learning-Arithmetic-with-a-Small-Language-Model-Using-RL.git](https://github.com/Ramzy70/Learning-Arithmetic-with-a-Small-Language-Model-Using-RL.git)
cd Learning-Arithmetic-with-a-Small-Language-Model-Using-RL
```
## 📂 Notebooks Description
* `code 0.8m params 10 epochs 10000 steps.ipynb`: Training the lightweight model (0.8M params) where RL shows the most significant impact (+13% accuracy).
* `code 3m params 20 epochs 3000 steps.ipynb`: Training the larger model (3M params) to demonstrate the "Capacity Threshold" hypothesis (RL yields diminishing returns).

---
**Author:** Amira Ramzi
*M2 Machine Vision and AI, Université Paris-Saclay*
