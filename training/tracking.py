from contextlib import contextmanager


@contextmanager
def vertex_run(project: str | None, location: str = "us-central1", experiment: str = "lexibot"):
    """Track a run in Vertex AI when a project is configured; otherwise run locally."""
    if not project:
        yield None
        return
    from google.cloud import aiplatform

    aiplatform.init(project=project, location=location, experiment=experiment)
    with aiplatform.start_run("qlora") as run:
        yield run


def log_metrics(run, metrics: dict[str, float]) -> None:
    if run:
        run.log_metrics(metrics)
