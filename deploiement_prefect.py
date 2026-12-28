from prefect.schedules import Cron

from pipeline_prefect import all_flow, train_flow, evaluate_flow


# Deploy the complete ML pipeline
all_flow.deploy(
    name="ml-pipeline-all",
    work_pool_name="ml-pool",
    schedule=Cron("0 8 * * *"),
)

# Deploy the training flow
train_flow.deploy(
    name="ml-pipeline-train",
    work_pool_name="ml-pool",
    schedule=Cron("0 9 * * *"),
)

# Deploy the evaluation flow
evaluate_flow.deploy(
    name="ml-pipeline-evaluate",
    work_pool_name="ml-pool",
    schedule=Cron("0 10 * * *"),
)

print("All Prefect deployments have been created!")
