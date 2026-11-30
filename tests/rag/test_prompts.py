from llmops_recap.evaluation.evaluate import is_refusal
from llmops_recap.index.store import Hit
from llmops_recap.rag.pipeline import format_context
from llmops_recap.rag.prompts import PROMPTS

EN_REFUSAL = "I don't know based on the available documentation."
PT_REFUSAL = "Não sei com base na documentação disponível."


def render_v2(question: str) -> str:
    hits = [
        Hit("a", "O DVC versiona dados.", "dvc/overview.pt.md", "dvc", 0.9),
        Hit("b", "DVC tracks data files.", "dvc/overview.md", "dvc", 0.8),
    ]
    return PROMPTS["v2"].format(context=format_context(hits), question=question)


def test_v2_language_instruction_comes_after_the_question():
    prompt = render_v2("How does DVC track data?")
    after_question = prompt.split("Question: How does DVC track data?", 1)[1]
    assert "same language as the question" in after_question
    assert after_question.rstrip().endswith("Answer:")


def test_v2_gives_refusal_sentence_in_both_languages():
    prompt = render_v2("What is Terraform?")
    assert EN_REFUSAL in prompt and PT_REFUSAL in prompt
    # The evaluation must recognise both sentences as refusals.
    assert is_refusal(EN_REFUSAL) and is_refusal(PT_REFUSAL)


def test_prompts_render_without_leftover_placeholders():
    for template in PROMPTS.values():
        prompt = template.format(context="[1] (s) t", question="q?")
        assert "{" not in prompt and "}" not in prompt
