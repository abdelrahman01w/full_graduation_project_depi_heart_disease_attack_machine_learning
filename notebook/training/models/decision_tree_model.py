from sklearn.tree import DecisionTreeClassifier

def get_model():
    model = DecisionTreeClassifier(
        random_state=42
    )
    return model
