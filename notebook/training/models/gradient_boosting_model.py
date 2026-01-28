from sklearn.ensemble import GradientBoostingClassifier

def get_model():
    model = GradientBoostingClassifier(
        random_state=42
    )
    return model
