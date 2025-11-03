import argparse
import os
import json
import pickle
import torch
from ffnn import FFNN, make_indices, make_vocab, convert_to_vector_representation, load_data, unk


def build_vocab_from_train(train_path):
    with open(train_path, 'r', encoding='utf-8') as f:
        training = json.load(f)
    tra = [(elt["text"].split(), int(elt["stars"] - 1)) for elt in training]
    vocab = make_vocab(tra)
    vocab, word2index, index2word = make_indices(vocab)
    return vocab, word2index, index2word


def load_vocab(vocab_path=None, train_path=None):
    if vocab_path and os.path.exists(vocab_path):
        with open(vocab_path, 'rb') as f:
            vocab, word2index, index2word = pickle.load(f)
        return vocab, word2index, index2word
    if train_path and os.path.exists(train_path):
        return build_vocab_from_train(train_path)
    raise FileNotFoundError('No vocab file found and no training data provided to build vocab.')


def load_test_data(test_path):
    with open(test_path, 'r', encoding='utf-8') as f:
        test = json.load(f)
    return [(elt["text"].split(), int(elt["stars"] - 1)) for elt in test]


def vectorize_data(data, word2index):
    # reuse convert_to_vector_representation semantics from ffnn.py
    vectorized = []
    for document, y in data:
        vector = torch.zeros(len(word2index))
        for word in document:
            index = word2index.get(word, word2index[unk])
            vector[index] += 1
        vectorized.append((vector, y))
    return vectorized


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True, help='path to saved model (.pt)')
    parser.add_argument('--vocab', required=False, help='path to vocab pickle (optional)')
    parser.add_argument('--test_data', required=True, help='path to test json')
    parser.add_argument('--train_data', required=False, help='path to training json (used to build vocab if no vocab pickle)')
    args = parser.parse_args()

    model_path = args.model
    vocab_path = args.vocab
    test_path = args.test_data

    if not os.path.exists(model_path):
        raise FileNotFoundError(f'Model file not found: {model_path}')
    if not os.path.exists(test_path):
        raise FileNotFoundError(f'Test file not found: {test_path}')

    # Load or build vocab
    vocab, word2index, index2word = load_vocab(vocab_path, args.train_data)

    # Load and vectorize test data
    test = load_test_data(test_path)
    test_vec = vectorize_data(test, word2index)

    # Load state_dict and infer dimensions
    state = torch.load(model_path, map_location='cpu')
    # Expect keys like 'W1.weight' in the state_dict
    if 'W1.weight' in state:
        w1 = state['W1.weight']
    else:
        # try with module prefix if saved from DataParallel or similar
        possible = [k for k in state.keys() if k.endswith('W1.weight')]
        if possible:
            w1 = state[possible[0]]
        else:
            raise KeyError('Could not find W1.weight in the model state_dict')

    h, input_dim = w1.shape

    # Construct model and load weights
    model = FFNN(input_dim=input_dim, h=h)
    model.load_state_dict(state)
    model.eval()

    # Evaluate
    correct = 0
    total = 0
    for input_vector, gold_label in test_vec:
        with torch.no_grad():
            predicted_vector = model(input_vector)
            predicted_label = int(torch.argmax(predicted_vector))
        correct += int(predicted_label == gold_label)
        total += 1

    acc = correct / total if total > 0 else 0.0
    print(f'Test examples: {total}')
    print(f'Correct: {correct}')
    print(f'Test accuracy: {acc:.4f}')


if __name__ == '__main__':
    main()
