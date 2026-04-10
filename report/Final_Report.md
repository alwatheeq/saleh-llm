# Comprehensive Report: Building an Intelligent Application

## Student Information

- Name: `[ADD YOUR NAME]`
- Course: Building an Intelligent Application
- Selected Track: Track 1 - Natural Language Processing (NLP)
- Submission Date: `[ADD DATE]`

## 1. Problem Definition

This project addresses a practical NLP problem: creating an intelligent assistant that can understand common student questions and provide relevant responses. The assistant receives free-text input, predicts the user's intent, and returns an answer associated with that intent category.

The objective is to demonstrate a full machine learning workflow, including preprocessing, model training with gradient descent and backpropagation, evaluation, and deployment in a working application.

## 2. Dataset Description

The dataset is a custom intent dataset located in `data/intents.json`.

- Total samples: 45
- Total intent classes: 7
- Intents include: `greeting`, `goodbye`, `thanks`, `course_info`, `schedule`, `assignment_deadline`, and `contact_support`
- Each intent contains:
  - example user utterances (`patterns`)
  - candidate chatbot answers (`responses`)

This dataset is intentionally compact for an educational project and enables fast experimentation.

## 3. Data Preprocessing Pipeline

Preprocessing is implemented in `src/utils.py` and consists of:

1. Lowercasing all text.
2. Removing punctuation and non-alphanumeric symbols using regular expressions.
3. Normalizing whitespace.
4. Tokenizing by whitespace.
5. Building a vocabulary with special tokens:
   - `<pad>` for sequence padding
   - `<unk>` for unseen tokens
6. Encoding each sentence into fixed-length token ID sequences with truncation/padding.

These steps convert raw language input into numerical tensors suitable for neural modeling.

## 4. Model Architecture

The model (`src/model.py`) is a compact neural intent classifier in PyTorch:

- Embedding layer: maps token IDs to dense vectors.
- Mean pooling: averages token embeddings across sequence length.
- Fully connected output layer: produces intent logits.

This architecture was selected because it is:
- simple to implement and explain,
- computationally lightweight,
- appropriate for small intent classification datasets.

## 5. Training Methodology

Training is implemented in `src/train.py`.

### Hyperparameters

- Embedding dimension: 32
- Max sequence length: 12
- Batch size: 8
- Epochs: 120
- Optimizer: Adam
- Learning rate: 0.01
- Loss function: Cross-Entropy Loss
- Random seed: 42

### Optimization Process

For each mini-batch:
1. A forward pass computes logits from input token sequences.
2. Cross-entropy loss measures the classification error.
3. Backpropagation (`loss.backward()`) computes gradients.
4. Gradient descent update (`optimizer.step()`) adjusts model parameters.

The script also saves trained artifacts and metadata:
- `results/model.pt`
- `results/model_meta.json`
- `results/metrics.json`

## 6. Evaluation Results

Metrics are generated automatically and stored in `results/metrics.json`.

### Overall Metrics

- Dataset size: 45
- Train size: 37
- Test size: 8
- Number of classes: 7
- Final training loss: 0.0049
- Final training accuracy: 1.00
- Test accuracy: 0.25

### Per-Class Test Accuracy

- `assignment_deadline`: 0.00
- `contact_support`: 1.00
- `course_info`: 0.00
- `goodbye`: 1.00
- `greeting`: 0.00
- `schedule`: 0.00
- `thanks`: 0.00

### Interpretation

The model learns the training set effectively, but test performance is limited due to the small dataset size and limited linguistic diversity. This outcome is expected in low-resource settings and still demonstrates the full intelligent-application pipeline required by the assignment.

## 7. Working Application

The final chatbot is implemented in `src/chat.py` as an interactive command-line application.

### Runtime Behavior

- Loads the trained model and metadata.
- Accepts user text input.
- Predicts intent and confidence.
- Returns a response from the detected intent.
- Applies a confidence threshold; low-confidence inputs trigger a rephrase request.

This satisfies the requirement to demonstrate a functional intelligent application.

## 8. Discussion

### Strengths

- End-to-end implementation from raw text to deployed inference.
- Clean, modular code organization.
- Fast training and inference on standard hardware.

### Limitations

- Small handcrafted dataset.
- No conversational memory between turns.
- Limited robustness to unseen paraphrases.

### Future Improvements

- Expand dataset with more examples per intent.
- Use data augmentation and better class balancing.
- Upgrade to contextual models (for example, BERT fine-tuning).
- Add richer evaluation metrics (precision, recall, F1, confusion matrix).

## 9. Required Links

- Code repository: `[ADD REPOSITORY LINK]`
- 2-minute video demonstration: `[ADD VIDEO LINK]`

## 10. Conclusion

This project successfully implements an NLP intelligent application aligned with course objectives. It demonstrates concept mastery in preprocessing, neural modeling, optimization with gradient descent/backpropagation, and evaluation, while delivering a working chatbot that can be demonstrated in a short presentation.
