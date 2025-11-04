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
from rnn import RNN, load_data


def train_and_record(train_path, val_path, hidden_dim, epochs, save_model_path=None, embedding_file='word_embedding.pkl', minibatch_size=16):
    random.seed(42)
    torch.manual_seed(42)

    train_data, valid_data = load_data(train_path, val_path)

    with open(embedding_file, 'rb') as ef:
        word_embedding = pickle.load(ef)

    embedding_dim = len(next(iter(word_embedding.values())))

    model = RNN(embedding_dim, hidden_dim)
    optimizer = optim.Adam(model.parameters(), lr=0.001)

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
        for minibatch_index in range(max(1, N // minibatch_size)):
            optimizer.zero_grad()
            loss = None
            for example_index in range(minibatch_size):
                idx = minibatch_index * minibatch_size + example_index
                if idx >= N:
                    break
                input_words, gold_label = train_data[idx]
                input_words = " ".join(input_words)
                import string as _string
                input_words = input_words.translate(str.maketrans('', '', _string.punctuation)).split()
                vectors = [word_embedding.get(i.lower(), word_embedding.get('unk')) for i in input_words]
                if len(vectors) == 0:
                    continue
                vectors = torch.tensor(vectors).view(len(vectors), 1, -1)
                output = model(vectors)
                example_loss = model.compute_Loss(output.view(1, -1), torch.tensor([gold_label]))
                loss = example_loss if loss is None else loss + example_loss
                predicted_label = int(torch.argmax(output))
                correct += int(predicted_label == gold_label)
                total += 1
                epoch_loss_examples += float(example_loss.item())
                example_count += 1
            if loss is None:
                continue
            loss = loss / minibatch_size
            loss.backward()
            optimizer.step()

        train_loss_avg = epoch_loss_examples / max(1, example_count)
        train_acc = correct / total if total > 0 else 0.0
        history['train_loss'].append(train_loss_avg)

        model.eval()
        correct, total = 0, 0
        misclassified = []
        for input_words, gold_label in valid_data:
            input_words = " ".join(input_words)
            import string as _string
            input_words = input_words.translate(str.maketrans('', '', _string.punctuation)).split()
            vectors = [word_embedding.get(i.lower(), word_embedding.get('unk')) for i in input_words]
            if len(vectors) == 0:
                continue
            vectors = torch.tensor(vectors).view(len(vectors), 1, -1)
            output = model(vectors)
            predicted_label = int(torch.argmax(output))
            if predicted_label != gold_label and len(misclassified) < 20:
                misclassified.append({
                    'text': " ".join(input_words),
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

    plt.figure(figsize=(8,5))
    epochs_x = list(range(1, len(history['train_loss'])+1))
    l1, = plt.plot(epochs_x, history['train_loss'], color='tab:blue', label='Training loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    ax2 = plt.twinx()
    l2, = ax2.plot(epochs_x, history['val_acc'], color='tab:orange', marker='o', label='Validation accuracy')
    ax2.set_ylabel('Validation accuracy')
    plt.title('RNN learning curve')
    fig = plt.gcf()
    fig.legend(handles=[l1, l2], labels=['Training loss', 'Validation accuracy'], loc='upper right')

    plot_path = os.path.join('saved_models', 'rnn_learning_curve.png')
    os.makedirs(os.path.dirname(plot_path), exist_ok=True)
    plt.savefig(plot_path, bbox_inches='tight')
    print(f"Saved learning curve to {plot_path}")

    mis_path = os.path.join('saved_models', 'rnn_misclassified.json')
    with open(mis_path, 'w', encoding='utf-8') as mf:
        json.dump(misclassified, mf, indent=2, ensure_ascii=False)
    print(f"Saved misclassified examples to {mis_path}")

    return history, plot_path, mis_path


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('-hd', '--hidden_dim', type=int, default=50)
    parser.add_argument('-e', '--epochs', type=int, default=5)
    parser.add_argument('--train_data', default='data/training.json')
    parser.add_argument('--val_data', default='data/validation.json')
    parser.add_argument('--save_model', default='saved_models/rnn_model_trained.pt')
    parser.add_argument('--embedding_file', default='word_embedding.pkl')
    args = parser.parse_args()

    train_and_record(args.train_data, args.val_data, args.hidden_dim, args.epochs, args.save_model, args.embedding_file)
