from prefect import serve
from pipeline_prefect import (
    all_flow,
    train_flow,
    evaluate_flow,
    code_flow,
)

all_deployment = all_flow.to_deployment(
    name="ml-pipeline-all",
    cron="0 2 * * *"
)

train_deployment = train_flow.to_deployment(
    name="ml-pipeline-train",
    cron="0 3 * * *"
)

evaluate_deployment = evaluate_flow.to_deployment(
    name="ml-pipeline-evaluate",
    cron="0 4 * * *"
)

code_deployment = code_flow.to_deployment(
    name="ml-pipeline-code",
    cron="0 5 * * *"
)

all_manual_deployment = all_flow.to_deployment(
    name="ml-pipeline-all-manual"
)

if __name__ == "__main__":
    serve(
        all_deployment,
        train_deployment,
        evaluate_deployment,
        code_deployment,
        all_manual_deployment,
    )
