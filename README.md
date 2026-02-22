# Sequential NLP Models: Fake News & Cyberbullying Detection

This repository contains deep learning models focused on Natural Language Processing (NLP) tasks using Recurrent Neural Networks (RNN) and Long Short-Term Memory (LSTM) algorithms. It features two end-to-end sentiment and text classification projects:

1. **Fake News Classification** (`fake_news_classification.ipynb`)
2. **Cyberbullying Detection** (`cyberbullying_detection.ipynb`)

Both projects demonstrate the end-to-end lifecycle of an NLP pipeline, from data ingestion and text cleaning to tokenization, padding, and model training using TensorFlow and Keras.

---

## 1. Fake News Classification

### Overview
This project classifies news articles into "Fake" or "True" categories. It utilizes a dataset separated into true and fake news CSVs, concatenating and shuffling them for training.

### Data Preprocessing
- **Text Cleaning:** Converts text to lowercase; removes punctuation, digits, HTML tags, and English stopwords using NLTK.
- **Tokenization:** Uses Keras `Tokenizer` with a vocabulary size of `4,000` words.
- **Padding:** Sentences are post-padded to a maximum length of `45` tokens.

### Model Architectures
Two distinct architectures are built and compared for this task:

#### **Model A: LSTM Network**
The core model relies on an LSTM layer to capture long-term temporal dependencies in the text sequences.

![LSTM Architecture Diagram](assets/lstm_architecture.png)
*   **Embedding Layer:** Maps the 4,000-word vocabulary into a 128-dimensional dense vector space. Input length is fixed at 45.
*   **SpatialDropout1D (0.4):** Drops entire 1D feature maps instead of individual elements to promote independence between feature maps and prevent overfitting.
*   **LSTM Layer (32 units):** The heart of the network. Includes `dropout=0.3` for input connections and `recurrent_dropout=0.2` for recurrent connections.
*   **Flatten Layer:** Flattens the 3D output of the LSTM into 2D for the dense layers.
*   **Dense Layer:** A final single-neuron dense layer with a `sigmoid` activation function to output a binary probability (Fake vs. True).

#### **Model B: Simple RNN Network**
A baseline model using a standard Recurrent Neural Network.

![RNN Architecture Diagram](assets/rnn_architecture.png)
*   **Embedding Layer:** Identical to the LSTM model (128 dimensions).
*   **SpatialDropout1D (0.4):** Applied for regularization.
*   **SimpleRNN Layer (32 units):** Replaces the LSTM layer. Uses `dropout=0.3`.
*   **Flatten & Dense Layers:** Flatten output passed to a 1-unit `sigmoid` activated dense layer.

**Compilation for both:**
- Optimizer: `Adam`
- Loss Function: `binary_crossentropy`
- Metrics: `accuracy`

---

## 2. Cyberbullying Detection (Social Media Reviews)

### Overview
This project aims to detect cyberbullying in social media texts, classifying posts into "Bullying" or "Not Bullying". 

### Data Preprocessing
- **Text Cleaning:** Adopts the same robust cleaning pipeline as the Fake News project.
- **Tokenization:** Uses an expanded vocabulary size of `5,000` words to capture more internet slang and diverse expressions.
- **Padding:** Sentences are post-padded to a maximum length of `45` tokens.

### Model Architectures
Similar to the Fake News project, this notebook evaluates both LSTM and RNN architectures, specifically tuned for the cyberbullying dataset.

#### **Model A: LSTM Network**
*   **Embedding Layer:** Maps the 5,000-word vocabulary into a 128-dimensional dense vector space. 
*   **SpatialDropout1D (0.5):** A higher dropout rate is used here (0.5 compared to 0.4 in the previous project) to aggressively combat overfitting on the social media dataset.
*   **LSTM Layer (32 units):** Uses `dropout=0.3`.  *(Note: recurrent_dropout was omitted in this architecture).*
*   **Flatten Layer & Dense Layer:** Flattens the output into a single-neuron dense layer with a `sigmoid` activation function.

#### **Model B: Simple RNN Network**
*   **Embedding Layer:** Identical to the LSTM (128 dimensions).
*   **SpatialDropout1D (0.5):** High dropout rate for regularization.
*   **SimpleRNN Layer (32 units):** Uses `dropout=0.3`.
*   **Flatten & Dense Layers:** Final 1-unit `sigmoid` dense layer.

---

## Usage
To run these notebooks, ensure you have the following dependencies installed:
`pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, `nltk`, `wordcloud`, and `tensorflow`.

You must update the dataset paths inside the `pd.read_csv()` functions to point to your local dataset directories before executing the cells.
