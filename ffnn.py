import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
import os
import time
import json
import pickle
from tqdm import tqdm
from argparse import ArgumentParser
 
unk = '<UNK>'
 
# ========== MODEL DEFINITION ==========
class FFNN(nn.Module):
    def __init__(self, input_dim, h):
        super(FFNN, self).__init__()
        self.h = h
        self.W1 = nn.Linear(input_dim, h)
        self.activation = nn.ReLU()
        self.output_dim = 5
        self.W2 = nn.Linear(h, self.output_dim)
        self.softmax = nn.LogSoftmax(dim=1)
        self.loss = nn.NLLLoss()
 
    def compute_Loss(self, predicted_vector, gold_label):
        return self.loss(predicted_vector, gold_label)
 
    def forward(self, input_vector):
        # Hidden layer
        h = self.activation(self.W1(input_vector))
        # Output layer
        z = self.W2(h)
        # Log probability distribution
        predicted_vector = self.softmax(z.view(1, -1))
        return predicted_vector
 
 
# ========== DATA UTILITIES ==========
 
def make_vocab(data):
    vocab = set()
    for document, _ in data:
        for word in document:
            vocab.add(word)
    return vocab
 
def make_indices(vocab):
    vocab_list = sorted(vocab)
    vocab_list.append(unk)
    word2index = {}
    index2word = {}
    for index, word in enumerate(vocab_list):
        word2index[word] = index
        index2word[index] = word
    vocab.add(unk)
    return vocab, word2index, index2word
 
def convert_to_vector_representation(data, word2index):
    vectorized_data = []
    for document, y in data:
        vector = torch.zeros(len(word2index))
        for word in document:
            index = word2index.get(word, word2index[unk])
            vector[index] += 1
        vectorized_data.append((vector, y))
    return vectorized_data
 
def load_data(train_data, val_data):
    with open(train_data) as training_f:
        training = json.load(training_f)
    with open(val_data) as valid_f:
        validation = json.load(valid_f)
 
    tra = [(elt["text"].split(), int(elt["stars"] - 1)) for elt in training]
    val = [(elt["text"].split(), int(elt["stars"] - 1)) for elt in validation]
    return tra, val
 
 
# ========== MAIN SCRIPT ==========
 
if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("-hd", "--hidden_dim", type=int, required=True, help="hidden_dim")
    parser.add_argument("-e", "--epochs", type=int, required=True, help="num of epochs to train")
    parser.add_argument("--train_data", required=True, help="path to training data")
    parser.add_argument("--val_data", required=True, help="path to validation data")
    parser.add_argument("--test_data", required=False, help="path to test data")
    parser.add_argument("--save_model", required=False, help="path to save trained model (state_dict)")
    parser.add_argument("--vocab_file", required=False, help="path to save vocab mapping (pickle)")
    parser.add_argument("--load_model", required=False, help="path to load trained model (state_dict)")
    parser.add_argument('--do_train', action='store_true')
    args = parser.parse_args()
 
    random.seed(42)
    torch.manual_seed(42)
 
    print("========== Loading data ==========")
    train_data, valid_data = load_data(args.train_data, args.val_data)
    vocab = make_vocab(train_data)
    vocab, word2index, index2word = make_indices(vocab)
 
    print("========== Vectorizing data ==========")
    train_data = convert_to_vector_representation(train_data, word2index)
    valid_data = convert_to_vector_representation(valid_data, word2index)
 
    model = FFNN(input_dim=len(vocab), h=args.hidden_dim)
    optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
 
    if args.load_model:
        model.load_state_dict(torch.load(args.load_model))
        print(f"✅ Loaded pretrained model from {args.load_model}")
 
    if args.do_train:
        print(f"========== Training for {args.epochs} epochs ==========")
        for epoch in range(args.epochs):
            model.train()
            optimizer.zero_grad()
            loss = None
            correct = 0
            total = 0
            start_time = time.time()
 
            random.shuffle(train_data)
            minibatch_size = 16
            N = len(train_data)
 
            for minibatch_index in tqdm(range(N // minibatch_size)):
                optimizer.zero_grad()
                loss = None
                for example_index in range(minibatch_size):
                    input_vector, gold_label = train_data[minibatch_index * minibatch_size + example_index]
                    predicted_vector = model(input_vector)
                    predicted_label = torch.argmax(predicted_vector)
                    correct += int(predicted_label == gold_label)
                    total += 1
                    example_loss = model.compute_Loss(predicted_vector.view(1, -1), torch.tensor([gold_label]))
                    loss = example_loss if loss is None else loss + example_loss
                loss = loss / minibatch_size
                loss.backward()
                optimizer.step()
 
            print(f"Training accuracy for epoch {epoch + 1}: {correct / total:.4f}")
            print(f"Training time: {time.time() - start_time:.2f}s")
 
            # Validation
            model.eval()
            correct, total = 0, 0
            for input_vector, gold_label in valid_data:
                predicted_vector = model(input_vector)
                predicted_label = torch.argmax(predicted_vector)
                correct += int(predicted_label == gold_label)
                total += 1
            print(f"Validation accuracy for epoch {epoch + 1}: {correct / total:.4f}")
 
        # Save model and vocab
        if args.save_model:
            os.makedirs(os.path.dirname(args.save_model), exist_ok=True)
            torch.save(model.state_dict(), args.save_model)
            print(f"✅ Saved model to {args.save_model}")
 
        if args.vocab_file:
            os.makedirs(os.path.dirname(args.vocab_file), exist_ok=True)
            with open(args.vocab_file, "wb") as f:
                pickle.dump((vocab, word2index, index2word), f)
            print(f"✅ Saved vocab to {args.vocab_file}")
 