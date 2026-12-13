import argparse
import numpy as np
import matplotlib.pyplot as plt

test_accuracy_hist = []

def parse_file(filepath, feature_num):
    labels, rows = [], []
    max_index = 0
    with open(filepath, "r") as f:
        for line in f:
            features = line.split() #identifies all features (labels, variable indecies, and variable values)
            labels.append(float(features[0])) #converts +1/-1 label into 1.0/-1.0
            vars = {}
            for v in features[1:]:
                i, val = v.split(":") #separates variable index and variable value
                vars[int(i)] = float(val)
                max_index = max(max_index, int(i))
            rows.append(vars)

    if feature_num == 0:
        feature_num = max_index

    X = np.zeros((len(rows), feature_num + 1))
    X[:, 0] = 1.0
    for r, feats in enumerate(rows):
        for index, value in feats.items():
            if index <= feature_num:
                X[r, index] = value
    return X, np.array(labels), feature_num

def print_xent_acc(w, xent_train, acc_train, X_test, y_test, i):
    xent_test = loss(w, X_test, y_test)
    acc_test = accuracy(w, X_test, y_test)
    test_accuracy_hist.append(acc_test)
    print(f"iter: {i}\tTRAIN xent: {xent_train:.3f}, acc: {acc_train:.3f}\tTEST xent: {xent_test:.3f}, acc: {acc_test:.3f}")

def dot_prod(w, x):
    sum = 0.0
    for i in range(len(w)):
        sum += w[i] * x[i]

    return sum

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))

def loss_precalc_prods(prods, y):
    total = 0.0
    for n in range(len(prods)):
        total += -np.log(sigmoid(y[n] * prods[n]))

    return (total / len(prods))

def loss(w, X, y):
    total = 0.0
    for n in range(len(X)):
        total += -np.log(sigmoid(y[n] * dot_prod(w, X[n])))

    return (total / len(X))

def accuracy_precalc_prods(prods, y):
    total = 0.0
    for n in range(len(prods)):
        prediction = 1.0 if prods[n] >= 0 else -1.0
        total += (y[n] == prediction)

    return (total / len(prods))

def accuracy(w, X, y):
    total = 0.0
    for n in range(len(X)):
        prediction = 1.0 if dot_prod(w, X[n]) >= 0 else -1.0
        total += (y[n] == prediction)

    return (total / len(X))

def train(X, y, lr, iter, X_test, y_test):
    w = np.zeros(X.shape[1])
    prods = []
    xent_hist = []
    acc_hist = []
    for i in range(iter):
        for n in range(len(y)):
            prods.append(dot_prod(w, X[n]))
            m = y[n] * prods[n]
            w += lr * (1 - sigmoid(m)) * y[n] * X[n]

        xent_train = loss_precalc_prods(prods, y)
        acc_train = accuracy_precalc_prods(prods, y)
        prods = []
        
        xent_hist.append(xent_train)
        acc_hist.append(acc_train)
        print_xent_acc(w, xent_train, acc_train, X_test, y_test, i)
    return w, xent_hist, acc_hist

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("train_file")
    parser.add_argument("test_file")
    args = parser.parse_args()

    X_train, y_train, d = parse_file(args.train_file, 0)
    X_test, y_test, _ = parse_file(args.test_file, d)

    w, xent_hist, acc_hist = train(X_train, y_train, args.lr, args.iterations, X_test, y_test)
    plt.plot(range(1, len(test_accuracy_hist) + 1), test_accuracy_hist)
    plt.title("Accuracy vs. Iteration Number")
    plt.xlabel("Iteration")
    plt.ylabel("Accuracy")
    plt.show()
