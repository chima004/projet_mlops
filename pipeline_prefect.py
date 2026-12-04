import argparse
import subprocess
import sys

from prefect import flow, task
import main


@task(name="Installation des dependances")
def install_task():
    main.install_dependencies()


@task(name="Formatage du code")
def format_task():
    subprocess.run(
        ["black", "main.py", "pipeline_prefect.py", "test_main.py"], check=True
    )


@task(name="Verification qualite")
def quality_task():
    subprocess.run(
        [
            "flake8",
            "--max-line-length=88",
            "main.py",
            "pipeline_prefect.py",
        ],
        check=True,
    )


@task(name="Verification securite")
def security_task():
    subprocess.run(["bandit", "-ll", "main.py", "pipeline_prefect.py"], check=True)


@task(name="Tests unitaires")
def test_task():
    subprocess.run(["pytest", "-v", "test_main.py"], check=True)


@task(name="Preparation des donnees")
def prepare_task():
    return main.prepare_data()


@task(name="Entrainement du modele")
def train_task(X_train, y_train):
    return main.train_model(X_train, y_train)


@task(name="Sauvegarde du modele")
def save_task(model):
    main.save_model(model)


@task(name="Chargement du modele")
def load_task():
    return main.load_model()


@task(name="Evaluation du modele")
def evaluate_task(model, X_test, y_test):
    return main.evaluate_model(model, X_test, y_test)


# Nouvelle tache : lancement de FastAPI
@task(name="Lancement de FastAPI")
def api_task():
    with open("uvicorn.log", "a") as log_file:
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "app:app",
                "--host",
                "0.0.0.0",
                "--port",
                "8000",
            ],
            stdout=log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

    print(f"FastAPI lance avec PID : {process.pid}")


@flow(name="code")
def code_flow():
    format_task()
    quality_task()
    security_task()
    test_task()


@flow(name="all")
def all_flow():
    code_flow()
    install_task()
    X_train, X_test, y_train, y_test = prepare_task()
    model = train_task(X_train, y_train)
    save_task(model)
    evaluate_task(model, X_test, y_test)


@flow(name="train")
def train_flow():
    X_train, X_test, y_train, y_test = prepare_task()
    train_task(X_train, y_train)


@flow(name="evaluate")
def evaluate_flow():
    X_train, X_test, y_train, y_test = prepare_task()
    model = load_task()
    evaluate_task(model, X_test, y_test)


# Nouveau flow : API
@flow(name="api")
def api_flow():
    api_task()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--flow",
        choices=["all", "entrainement", "evaluate", "code", "api"],
        required=True,
    )

    args = parser.parse_args()

    if args.flow == "all":
        all_flow()
    elif args.flow == "entrainement":
        train_flow()
    elif args.flow == "evaluate":
        evaluate_flow()
    elif args.flow == "code":
        code_flow()
    elif args.flow == "api":
        api_flow()
