# PS-LIME: Local Black-Box Explanations with Pattern Structures

A big research-oriented homework for the **Ordered Sets for Data Analysis**
course at Moscow's HSE University.

This project is inspired by LIME: explain a complex model locally, around one
selected instance. In classical LIME, an explainer generates perturbed samples,
asks the black-box model to label them, and fits a simple local surrogate model,
often a sparse linear model.

In this project, the local surrogate is replaced by an FCA-based or
pattern-structure-based model. The explanation is not just a list of feature
weights. The main explanation object is a local concept lattice, or a meaningful
fragment of it. Its concepts can be used as local classifiers, while the lattice
order lets us inspect more general and more specific explanations.

## Task Description

The goal was to choose a binary classification task, train a black-box model, and
build local explanations for several of its predictions using Formal Concept
Analysis or pattern structures.

The pipeline:

1. Train a black-box classifier `f`.
2. Choose a test instance `x` to explain.
3. Generate a local neighborhood `N(x)` using perturbations.
4. Get pseudo-labels `f(z)` for every perturbed sample `z`.
5. Build a local formal context or a local pattern structure.
6. Build a local concept lattice or a restricted lattice fragment.
7. Select concepts that can serve as local classifiers.

## Notes

This LIME-style explainer enables the user to:

1. Explain the difference between black-box model quality and local explanation
   quality.
2. Generate local perturbations and pseudo-label them with a black-box model.
3. Build a local formal context or a local pattern structure.
4. Compute local concepts and analyze their order.
5. Select pure concepts or alpha-weak concepts as local classifiers.
6. Evaluate local fidelity, stability, and explanation compactness.
7. Interpret movement through the lattice: more general and more specific
   classifiers.

## To-do List

### Basic solution

☑️ Find an open dataset for binary classification.<br>
☑️ Perform EDA and preprocessing.<br>
☑️ Train a black-box model: Random Forest, XGBoost, nonlinear SVM, or a small neural network.<br>
☑️ Choose 5-10 test instances to explain.<br>
☑️ Implement local perturbation generation around each instance.<br>
☑️ Obtain black-box pseudo-labels for the perturbed samples.<br>
☑️ Build a local context or a local pattern structure.<br>
☑️ Build a local concept lattice or a restricted lattice diagram.<br>
☑️ Select local concepts/classifiers.<br>
☑️ Compute local fidelity of the explanation to the black-box model.<br>
🚧 Prepare a PDF report and a short presentation.<br>

### Good solution

☑️ Compare several local-neighborhood generation strategies.<br>
☑️ Implement proximity weights or a similarity kernel around the explained
      instance.<br>
☑️ Compare pure concepts with alpha-weak concepts.<br>
☑️ Implement several concept scoring metrics: support, purity, weighted
      fidelity, stability-inspired score.<br>
☑️ Compare PS-LIME with LIME or SHAP.<br>
☑️ Show local lattices for 2-3 instances and explain paths from a general
      concept to more specific concepts.

### Excellent solution

☑️ Study explanation stability under different random seeds.<br>
🚧 Add counterfactual analysis: which minimal changes flip the black-box
      prediction.<br>
🚧 Add alterfactual analysis: which features can change without changing the
      black-box prediction.<br>
☑️ Add constraints that keep the local lattice small and inspectable.<br>
☑️ Test the approach on several datasets or several black-box models.<br>
☑️ Propose your own local-context construction strategy.

## Repository structure

This repository contains:

☑️ Working code for experiment reproduction<br>
🚧 one main notebook demonstrating the full pipeline<br>
🚧 a PDF report<br>
🚧 a short presentation<br>
🚧 saved examples of local explanations<br>
🚧 `requirements.txt` or `pyproject.toml`<br>
🚧 `README.md` or `README_EN.md` with reproduction instructions<br>

The report must describe not only the accuracy of the black-box model, but also
the quality of explanations: local fidelity, compactness, stability, and the
interpretability of local concepts.

## Recommended Repository Structure

```text
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
│   ├── 01_eda_and_blackbox.ipynb
│   ├── 02_local_contexts.ipynb
│   └── 03_ps_lime_explanations.ipynb
├── src/
│   ├── data.py
│   ├── blackbox.py
│   ├── perturbation.py
│   ├── local_context.py
│   ├── pattern_structure.py
│   ├── lattice.py
│   ├── concept_scoring.py
│   ├── explanations.py
│   └── evaluation.py
├── outputs/
│   ├── local_lattices/
│   └── explanations/
├── reports/
│   ├── report.pdf
│   └── presentation.pdf
├── requirements.txt
└── README.md
```

## Recommended References

- B. Ganter, R. Wille. *Formal Concept Analysis: Mathematical Foundations*.
- B. Ganter, S. O. Kuznetsov. *Pattern Structures and Their Projections*.
- S. O. Kuznetsov. *Pattern Structures for Analyzing Complex Data*.
- S. O. Kuznetsov. *Fitting Pattern Structures to Knowledge Discovery in Big
  Data*.
- M. T. Ribeiro, S. Singh, C. Guestrin. *"Why Should I Trust You?": Explaining
  the Predictions of Any Classifier*.

## Student implementation / internship example

An independent implementation and experimental study of the proposed
Pattern-Structure-based local explanation approach was developed by
Denis Ushakov during a summer research internship at the HSE
International Laboratory for Intelligent Systems and Structural Analysis.

The implementation includes:
- local neighborhood generation;
- Interval Pattern Structure explanations;
- generalization graphs;
- comparison with a Decision Tree surrogate;
- experiments on the Breast Cancer Wisconsin dataset.

Repository:
https://github.com/DeNNazaVR/AI
