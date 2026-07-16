import pytest

from utils import *

server = ServerPreset.tinyllama2()

FORCED_TEXT = "The quick brown fox jumps over the lazy dog"
GRAMMAR = '%llguidance {}\nstart: "' + FORCED_TEXT + '"'

# llguidance needs -DLLAMA_LLGUIDANCE=ON, and a BPE model: the tiny default test model has a
# SentencePiece tokenizer, which llguidance cannot map back to bytes here
pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(
        not is_llguidance_test_allowed(),
        reason="needs a server built with -DLLAMA_LLGUIDANCE=ON, set LLGUIDANCE_TESTS=1",
    ),
]


@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.tinyllama2()
    server.model_hf_repo = "bartowski/Qwen_Qwen3-0.6B-GGUF:Q4_K_M"
    server.model_hf_file = None
    server.n_ctx = 1024
    server.n_batch = 128
    server.n_slots = 1


def request_forced(jump_forward: bool | None = None, **extra):
    data = {
        "prompt": "Repeat after me:",
        "n_predict": 64,
        "temperature": 0.0,
        "grammar": GRAMMAR,
        **extra,
    }
    if jump_forward is not None:
        data["jump_forward"] = jump_forward
    res = server.make_request("POST", "/completion", data=data)
    assert res.status_code == 200, res.body
    return res.body


def test_jump_forward_forces_tokens():
    global server
    server.start(timeout_seconds=15 * 60)
    body = request_forced()
    assert body["content"].strip() == FORCED_TEXT, body["content"]
    # the grammar leaves one continuation after the first token, so most of the run is forced
    assert body["timings"]["ff_n"] > 0, body["timings"]


def test_jump_forward_can_be_disabled():
    global server
    server.start(timeout_seconds=15 * 60)
    body = request_forced(jump_forward=False)
    assert body["content"].strip() == FORCED_TEXT, body["content"]
    # ff_n is only reported when tokens were actually forced
    assert "ff_n" not in body["timings"], body["timings"]


def test_jump_forward_output_is_identical():
    global server
    server.start(timeout_seconds=15 * 60)
    on = request_forced(jump_forward=True)
    off = request_forced(jump_forward=False)
    assert on["content"] == off["content"], (on["content"], off["content"])
    assert on["timings"]["predicted_n"] == off["timings"]["predicted_n"]


def test_jump_forward_n_probs():
    global server
    server.start(timeout_seconds=15 * 60)
    body = request_forced(n_probs=10)
    assert body["timings"]["ff_n"] > 0, body["timings"]

    probs = body["completion_probabilities"]
    assert len(probs) > 1, probs

    # a forced token has no alternatives: probability 1, so logprob 0
    forced = [tok for tok in probs if len(tok["top_logprobs"]) == 1]
    assert len(forced) > 0, probs
    for tok in forced:
        assert tok["logprob"] == 0.0, tok
        assert tok["top_logprobs"][0]["id"] == tok["id"], tok
