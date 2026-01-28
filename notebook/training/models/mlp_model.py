from sklearn.neural_network import MLPClassifier

def get_model():
    model = MLPClassifier(
        hidden_layer_sizes=(64, 32),
        max_iter=300,
        random_state=42
    )
    return model
