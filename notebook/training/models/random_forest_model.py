from sklearn.ensemble import RandomForestClassifier

def get_model():
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1
    )
    return model
