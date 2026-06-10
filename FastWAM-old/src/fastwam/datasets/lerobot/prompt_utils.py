from __future__ import annotations

from string import Formatter


DEFAULT_PROMPT_TEMPLATE = (
    "A video recorded from a robot's point of view executing the following instruction: {task}"
)


def template_uses_subtask(prompt_template: str) -> bool:
    for _, field_name, _, _ in Formatter().parse(str(prompt_template)):
        if field_name == "subtask":
            return True
    return False


def format_instruction_prompt(
    *,
    task: str,
    prompt_template: str = DEFAULT_PROMPT_TEMPLATE,
    subtask: str | None = None,
    require_subtask: bool = False,
) -> str:
    task_text = str(task).strip()
    if task_text == "":
        raise ValueError("`task` must be a non-empty string for prompt formatting.")

    template = str(prompt_template)
    uses_subtask = template_uses_subtask(template)

    if uses_subtask:
        subtask_text = None if subtask is None else str(subtask).strip()
        if require_subtask and (subtask_text is None or subtask_text == ""):
            raise ValueError(
                "Prompt template requires `{subtask}` but subtask is missing/empty "
                "and strict mode is enabled."
            )
        if subtask_text is None:
            subtask_text = ""
        return template.format(task=task_text, subtask=subtask_text)

    return template.format(task=task_text)
