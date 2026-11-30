import json

import httpx

from llmops_recap.monitoring.traffic import send_traffic


def test_send_traffic_tags_requests_and_counts_200(tmp_path):
    questions = tmp_path / "q.jsonl"
    questions.write_text(
        "\n".join(json.dumps({"question": q}) for q in ["a?", "b?", "fail?"]) + "\n",
        encoding="utf-8",
    )
    seen: list[tuple[str, str, str | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        question = json.loads(request.content)["question"]
        seen.append((request.url.path, question, request.headers.get("X-Traffic-Tag")))
        return httpx.Response(503 if question == "fail?" else 200, json={})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    ok = send_traffic(
        "http://gateway.local/", questions, n=20, concurrency=3, tag="reference", client=client
    )

    assert len(seen) == 20
    assert {path for path, _, _ in seen} == {"/ask"}
    assert {tag for _, _, tag in seen} == {"reference"}
    assert ok == sum(q != "fail?" for _, q, _ in seen)


def test_send_traffic_sampling_is_reproducible(tmp_path):
    questions = tmp_path / "q.jsonl"
    questions.write_text(
        "\n".join(json.dumps({"question": f"q{i}"}) for i in range(10)), encoding="utf-8"
    )

    def run(seed: int) -> list[str]:
        sent: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            sent.append(json.loads(request.content)["question"])
            return httpx.Response(200, json={})

        client = httpx.Client(transport=httpx.MockTransport(handler))
        send_traffic("http://g", questions, n=15, concurrency=1, tag="t", seed=seed, client=client)
        return sent

    assert run(7) == run(7)
    assert run(7) != run(8)
