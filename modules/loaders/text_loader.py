from datapizza.core.models import PipelineComponent


class TextLoader(PipelineComponent):
    def _run(self, path: str) -> str:
        with open(path, encoding="utf-8") as f:
            return f.read()
