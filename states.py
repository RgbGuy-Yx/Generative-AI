from typing import TypedDict


class WorkflowState(TypedDict, total=False):
    raw_text: str
    edited_text: str
    script: str
    output: str
