import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
import os
import time
import json
import string
import pickle
from tqdm import tqdm
from argparse import ArgumentParser
 
unk = '<UNK>'
 
class RNN(nn.Module):
    def __init__(self, input_dim, h):
        super(RNN, self).__init__()
        self.h = h
        self.numOfLayer = 1
        self.rnn = nn.RNN(input_dim, h, self.numOfLayer, nonlinearity='tanh')
        self.W = nn.Linear(h, 5)
        self.softmax = nn.LogSoftmax(dim=1)
        self.loss = nn.NLLLoss()
 
    def compute_Loss(self, predicted_vector, gold_label):
        return self.loss(predicted_vector, gold_label)
 
    def forward(self, inputs):
        # inputs: (seq_len, batch=1, input_dim)
        outputs, hidden = self.rnn(inputs)
        # Sum the output representations for all time steps
        summed_output = torch.sum(outputs, dim=0)
        # Pass through linear layer
        z = self.W(summed_output)
        # Obtain probability distribution
        predicted_vector = self.softmax(z)
        return predicted_vector
 
 
def load_data(train_data, val_data):
    with open(train_data) as training_f:
        training = json.load(training_f)
    with open(val_data) as valid_f:
        validation = json.load(valid_f)
 
    tra = [(elt["text"].split(), int(elt["stars"] - 1)) for elt in training]
    val = [(elt["text"].split(), int(elt["stars"] - 1)) for elt in validation]
    return tra, val
 
 
if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("-hd", "--hidden_dim", type=int, required=True)
    parser.add_argument("-e", "--epochs", type=int, required=True)
    parser.add_argument("--train_data", required=True)
    parser.add_argument("--val_data", required=True)
    parser.add_argument("--test_data", required=False)
    parser.add_argument("--save_model", required=False)
    parser.add_argument("--load_model", required=False)
    parser.add_argument("--embedding_file", default="./word_embedding.pkl")
    parser.add_argument('--do_train', action='store_true')
    args = parser.parse_args()
 
    print("========== Loading data ==========")
    train_data, valid_data = load_data(args.train_data, args.val_data)
 
    print("========== Loading embeddings ==========")
    word_embedding = pickle.load(open(args.embedding_file, 'rb'))
    embedding_dim = len(next(iter(word_embedding.values())))
    model = RNN(embedding_dim, args.hidden_dim)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
 
    if args.load_model:
        model.load_state_dict(torch.load(args.load_model))
        print(f"✅ Loaded pretrained model from {args.load_model}")
 
    if args.do_train:
        print(f"========== Training for {args.epochs} epochs ==========")
        epoch = 0
        last_train_acc = 0
        last_val_acc = 0
 
        while epoch < args.epochs:
            model.train()
            random.shuffle(train_data)
            correct, total = 0, 0
            minibatch_size = 16
            N = len(train_data)
 
            for minibatch_index in tqdm(range(N // minibatch_size)):
                optimizer.zero_grad()
                loss = None
                for example_index in range(minibatch_size):
                    input_words, gold_label = train_data[minibatch_index * minibatch_size + example_index]
                    input_words = " ".join(input_words)
                    input_words = input_words.translate(str.maketrans("", "", string.punctuation)).split()
                    vectors = [word_embedding.get(i.lower(), word_embedding['unk']) for i in input_words]
                    vectors = torch.tensor(vectors).view(len(vectors), 1, -1)
                    output = model(vectors)
                    example_loss = model.compute_Loss(output.view(1, -1), torch.tensor([gold_label]))
                    loss = example_loss if loss is None else loss + example_loss
                    predicted_label = torch.argmax(output)
                    correct += int(predicted_label == gold_label)
                    total += 1
                loss = loss / minibatch_size
                loss.backward()
                optimizer.step()
 
            train_acc = correct / total
            print(f"Training accuracy for epoch {epoch + 1}: {train_acc:.4f}")
 
            # Validation
            model.eval()
            correct, total = 0, 0
            for input_words, gold_label in valid_data:
                input_words = " ".join(input_words)
                input_words = input_words.translate(str.maketrans("", "", string.punctuation)).split()
                vectors = [word_embedding.get(i.lower(), word_embedding['unk']) for i in input_words]
                vectors = torch.tensor(vectors).view(len(vectors), 1, -1)
                output = model(vectors)
                predicted_label = torch.argmax(output)
                correct += int(predicted_label == gold_label)
                total += 1
            val_acc = correct / total
            print(f"Validation accuracy for epoch {epoch + 1}: {val_acc:.4f}")
 
            if val_acc < last_val_acc and train_acc > last_train_acc:
                print("Stopping early to prevent overfitting.")
                break
 
            last_val_acc, last_train_acc = val_acc, train_acc
            epoch += 1
 
        if args.save_model:
            os.makedirs(os.path.dirname(args.save_model), exist_ok=True)
            torch.save(model.state_dict(), args.save_model)
            print(f"✅ Saved model to {args.save_model}")
 