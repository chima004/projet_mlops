from prefect import flow, task
import main


@task(name="Installation des dependances")
def install_task():
    main.install_dependencies()


@task(name="Preparation des donnees")
def prepare_task():
    return main.prepare_data()


@task(name="Entrainement")
def train_task(X_train, y_train):
    return main.train_model(X_train, y_train)


@task(name="Sauvegarde")
def save_task(model):
    main.save_model(model)


@task(name="Chargement")
def load_task():
    return main.load_model()


@task(name="Evaluation")
def evaluate_task(model, X_test, y_test):
    return main.evaluate_model(model, X_test, y_test)


@task(name="Prediction")
def predict_task():
    return main.predict([5.1, 3.5, 1.4, 0.2])


@flow(name="Train")
def train_flow():
    X_train, X_test, y_train, y_test = prepare_task()
    model = train_task(X_train, y_train)
    save_task(model)


@flow(name="Evaluate")
def evaluate_flow():
    X_train, X_test, y_train, y_test = prepare_task()
    model = load_task()
    evaluate_task(model, X_test, y_test)


@flow(name="Code")
def code_flow():
    install_task()


@flow(name="All")
def all_flow():
    code_flow()
    train_flow()
    evaluate_flow()
    predict_task()


if __name__ == "__main__":
    all_flow()
