from main import prepare_data


def test_prepare_data():
    X_train, X_test, y_train, y_test = prepare_data()

    assert X_train.shape == (120, 4)
    assert X_test.shape == (30, 4)
    assert len(y_train) == 120
    assert len(y_test) == 30
