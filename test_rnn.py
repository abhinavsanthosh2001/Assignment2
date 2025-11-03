import argparse
import os
import json
import pickle
import torch
import string
from rnn import RNN


def load_test_data(test_path):
    with open(test_path, 'r', encoding='utf-8') as f:
        test = json.load(f)
    return [(elt["text"].split(), int(elt["stars"] - 1)) for elt in test]


def words_to_tensor(words, word_embedding):
    # words: list of tokens
    text = " ".join(words)
    text = text.translate(str.maketrans('', '', string.punctuation)).split()
    vectors = [word_embedding.get(w.lower(), word_embedding.get('unk')) for w in text]
    if vectors is None or len(vectors) == 0:
        # fallback to unk embedding if sentence becomes empty
        vectors = [word_embedding.get('unk')]
    tensor = torch.tensor(vectors, dtype=torch.float).view(len(vectors), 1, -1)
    return tensor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True, help='path to saved RNN model (.pt)')
    parser.add_argument('--embedding_file', required=True, help='path to word embedding pickle')
    parser.add_argument('--test_data', required=True, help='path to test json')
    args = parser.parse_args()

    model_path = args.model
    emb_path = args.embedding_file
    test_path = args.test_data

    if not os.path.exists(model_path):
        raise FileNotFoundError(f'Model file not found: {model_path}')
    if not os.path.exists(emb_path):
        raise FileNotFoundError(f'Embedding file not found: {emb_path}')
    if not os.path.exists(test_path):
        raise FileNotFoundError(f'Test file not found: {test_path}')

    # Load embeddings
    word_embedding = pickle.load(open(emb_path, 'rb'))
    # infer embedding dim
    embedding_dim = len(next(iter(word_embedding.values())))

    # Load test data and vectorize
    test = load_test_data(test_path)

    # Load state_dict
    state = torch.load(model_path, map_location='cpu')
    # find W weight to infer hidden dim
    if 'W.weight' in state:
        w = state['W.weight']
    else:
        possible = [k for k in state.keys() if k.endswith('W.weight')]
        if possible:
            w = state[possible[0]]
        else:
            raise KeyError('Could not find W.weight in the model state_dict')
    # w shape is (out_features, in_features) where in_features == hidden_dim
    hidden_dim = w.shape[1]

    # build model and load weights
    model = RNN(embedding_dim, hidden_dim)
    model.load_state_dict(state)
    model.eval()

    correct = 0
    total = 0
    with torch.no_grad():
        for words, gold_label in test:
            vectors = words_to_tensor(words, word_embedding)
            output = model(vectors)
            predicted_label = int(torch.argmax(output))
            correct += int(predicted_label == gold_label)
            total += 1

    acc = correct / total if total > 0 else 0.0
    print(f'Test examples: {total}')
    print(f'Correct: {correct}')
    print(f'Test accuracy: {acc:.4f}')


if __name__ == '__main__':
    main()
