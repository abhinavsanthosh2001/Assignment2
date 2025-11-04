import os
import random
import time
import json
import pickle
import argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
import torch.optim as optim
from ffnn import FFNN, load_data, make_vocab, make_indices, convert_to_vector_representation, unk


def train_and_record(train_path, val_path, hidden_dim, epochs, save_model_path=None, vocab_file=None, minibatch_size=16):
    random.seed(42)
    torch.manual_seed(42)

    train_data, valid_data = load_data(train_path, val_path)
    vocab = make_vocab(train_data)
    vocab, word2index, index2word = make_indices(vocab)
    train_data = convert_to_vector_representation(train_data, word2index)
    valid_data = convert_to_vector_representation(valid_data, word2index)

    model = FFNN(input_dim=len(vocab), h=hidden_dim)
    optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)

    history = {
        'train_loss': [],
        'val_acc': []
    }

    N = len(train_data)

    for epoch in range(epochs):
        model.train()
        epoch_loss_examples = 0.0
        example_count = 0
        correct = 0
        total = 0
        start_time = time.time()

        random.shuffle(train_data)
        for minibatch_index in range(N // minibatch_size):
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
                epoch_loss_examples += float(example_loss.item())
                example_count += 1
            loss = loss / minibatch_size
            loss.backward()
            optimizer.step()

        train_loss_avg = epoch_loss_examples / max(1, example_count)
        train_acc = correct / total if total > 0 else 0.0
        history['train_loss'].append(train_loss_avg)

        model.eval()
        correct, total = 0, 0
        misclassified = []
        for (input_vector, gold_label), raw in zip(valid_data, []):

            pass

        with open(val_path) as vf:
            val_raw = json.load(vf)
        val_pairs = [(elt['text'].split(), int(elt['stars'] - 1)) for elt in val_raw]

        for tokens, gold_label in val_pairs:
            vector = torch.zeros(len(word2index))
            for word in tokens:
                idx = word2index.get(word, word2index[unk])
                vector[idx] += 1
            predicted_vector = model(vector)
            predicted_label = int(torch.argmax(predicted_vector))
            if predicted_label != gold_label and len(misclassified) < 20:
                misclassified.append({
                    'text': " ".join(tokens),
                    'gold': int(gold_label),
                    'pred': int(predicted_label)
                })
            correct += int(predicted_label == gold_label)
            total += 1

        val_acc = correct / total if total > 0 else 0.0
        history['val_acc'].append(val_acc)

        epoch_time = time.time() - start_time
        print(f"Epoch {epoch+1}/{epochs} - train_loss_avg={train_loss_avg:.4f} train_acc={train_acc:.4f} val_acc={val_acc:.4f} time={epoch_time:.2f}s")

    if save_model_path:
        os.makedirs(os.path.dirname(save_model_path), exist_ok=True)
        torch.save(model.state_dict(), save_model_path)
        print(f"Saved model to {save_model_path}")

    if vocab_file:
        os.makedirs(os.path.dirname(vocab_file), exist_ok=True)
        with open(vocab_file, 'wb') as f:
            pickle.dump((vocab, word2index, index2word), f)
        print(f"Saved vocab to {vocab_file}")

    plt.figure(figsize=(8,5))
    epochs_x = list(range(1, epochs+1))
    l1, = plt.plot(epochs_x, history['train_loss'], color='tab:blue', label='Training loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    ax2 = plt.twinx()
    l2, = ax2.plot(epochs_x, history['val_acc'], color='tab:orange', marker='o', label='Validation accuracy')
    ax2.set_ylabel('Validation accuracy')
    plt.title('FFNN learning curve')
    fig = plt.gcf()
    fig.legend(handles=[l1, l2], labels=['Training loss', 'Validation accuracy'], loc='upper right')

    plot_path = os.path.join('saved_models', 'ffnn_learning_curve.png')
    os.makedirs(os.path.dirname(plot_path), exist_ok=True)
    plt.savefig(plot_path, bbox_inches='tight')
    print(f"Saved learning curve to {plot_path}")

    mis_path = os.path.join('saved_models', 'ffnn_misclassified.json')
    with open(mis_path, 'w', encoding='utf-8') as mf:
        json.dump(misclassified, mf, indent=2, ensure_ascii=False)
    print(f"Saved misclassified examples to {mis_path}")

    return history, plot_path, mis_path


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('-hd', '--hidden_dim', type=int, default=50)
    parser.add_argument('-e', '--epochs', type=int, default=8)
    parser.add_argument('--train_data', default='data/training.json')
    parser.add_argument('--val_data', default='data/validation.json')
    parser.add_argument('--save_model', default='saved_models/ffnn_model_trained.pt')
    parser.add_argument('--vocab_file', default='saved_models/vocab.pkl')
    args = parser.parse_args()

    train_and_record(args.train_data, args.val_data, args.hidden_dim, args.epochs, args.save_model, args.vocab_file)
