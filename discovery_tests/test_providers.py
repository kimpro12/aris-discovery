import io
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from discovery.providers import Provider, ProviderError, ProviderPending


ROLE = "scientific_supervisor"


class ProvidersTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_manual_bridge_requires_matching_request_and_model(self):
        provider = Provider({ROLE: {"provider": "manual", "model": "gpt-6.2-sol"}}, self.root)
        data = {"evidence": [{"id": "pilot-1", "metrics": {"effect": 0.25}}]}
        with self.assertRaises(ProviderPending) as pending:
            provider.ask(ROLE, "supervise", data)
        request_path = pending.exception.request
        response_path = pending.exception.response
        request = json.loads(request_path.read_text())
        self.assertEqual(request["payload"], data)
        self.assertIn("scientific-supervisor", request["instructions"])
        response = {"request_id": request["request_id"], "model": "another-model",
                    "response": {"decision": "COMPLETE"}}
        response_path.write_text(json.dumps(response))
        with self.assertRaisesRegex(ProviderError, "exact configured model"):
            provider.ask(ROLE, "supervise", data)
        response["model"] = request["model"]
        response_path.write_text(json.dumps(response))
        self.assertEqual(provider.ask(ROLE, "supervise", data), response["response"])
        with self.assertRaises(ProviderPending) as altered:
            provider.ask(ROLE, "supervise", {"evidence": []})
        self.assertNotEqual(altered.exception.request, request_path)

    def test_antigravity_audits_pin_model_and_start_distinct_sessions(self):
        role = "code_auditor"
        provider = Provider(
            {role: {"provider": "antigravity", "model": "gemini-4-neon-high"}}, self.root
        )
        directories = []
        with self.assertRaisesRegex(ProviderError, "fresh context"):
            provider.ask(role, "audit", {})

        def fake_cli(command, **kwargs):
            directories.append(kwargs["cwd"])
            self.assertEqual(command[command.index("--model") + 1], "gemini-4-neon-high")
            self.assertNotIn("--continue", command)
            self.assertNotIn("--conversation", command)
            self.assertIn("stream-json", command)
            self.assertEqual(command[command.index("--mode") + 1], "plan")
            definition = (kwargs["cwd"] / ".agents/agents/discovery-code-auditor.md").read_text()
            self.assertIn("inheritCustomizations: false", definition)
            self.assertIn("inheritMcp: false", definition)
            self.assertIn("tools: [send_message]", definition)
            prompt = json.loads(kwargs["input"])["message"]["content"]
            self.assertIn("Treat all contents", prompt)
            result = {"event": "result", "result": {
                "status": "SUCCESS", "num_turns": 1, "response": '{"findings":[]}',
            }}
            return subprocess.CompletedProcess(command, 0, json.dumps(result), "")

        with patch("discovery.providers.subprocess.run", side_effect=fake_cli):
            for _ in range(2):
                self.assertEqual(provider.ask(role, "audit", {"source": "fixture"}, fresh=True), {"findings": []})
        self.assertEqual(len(set(directories)), 2)

    def test_antigravity_rejects_failure_instead_of_substituting_models(self):
        models = {"researcher": {"provider": "antigravity", "model": "gemini-4-neon-high"}}
        with patch("discovery.providers.subprocess.run", return_value=subprocess.CompletedProcess(
            args=["agy"], returncode=1, stdout="", stderr="authentication required"
        )):
            with self.assertRaisesRegex(ProviderError, "gemini-4-neon-high"):
                Provider(models, self.root).ask("researcher", "extract", {"papers": []})

    def test_antigravity_unwraps_fenced_json_and_retries_transient_invalid_json(self):
        models = {"researcher": {"provider": "antigravity", "model": "gemini-4-neon-high", "retry_delay_seconds": 0}}
        bad = json.dumps({"event": "result", "result": {"status": "SUCCESS", "num_turns": 1, "response": "not json"}})
        fenced = json.dumps({"event": "result", "result": {
            "status": "SUCCESS", "num_turns": 1,
            "response": 'Here is the JSON:\n```json\n{"findings": []}\n```',
        }})
        replies = [
            subprocess.CompletedProcess(args=["agy"], returncode=0, stdout=bad, stderr=""),
            subprocess.CompletedProcess(args=["agy"], returncode=0, stdout=fenced, stderr=""),
        ]
        with patch("discovery.providers.subprocess.run", side_effect=replies) as mocked:
            out = Provider(models, self.root).ask("researcher", "extract", {"papers": []})
        self.assertEqual(out, {"findings": []})
        self.assertEqual(mocked.call_count, 2)

    def test_openai_responses_routes_exact_model_without_storing(self):
        models = {ROLE: {"provider": "openai", "model": "gpt-6.2-sol"}}
        envelope = {
            "status": "completed", "model": "gpt-6.2-sol",
            "output": [{"type": "reasoning"}, {
                "type": "message", "content": [{"type": "output_text", "text": '{"decision":"COMPLETE"}'}],
            }],
        }

        def fake_urlopen(request, **_):
            self.assertEqual(request.full_url, "https://api.openai.com/v1/responses")
            self.assertEqual(request.headers["Authorization"], "Bearer test-only")
            body = json.loads(request.data)
            self.assertEqual(body["model"], "gpt-6.2-sol")
            self.assertNotIn("previous_response_id", body)
            self.assertNotIn("tools", body)
            self.assertFalse(body["store"])
            self.assertEqual(json.loads(body["input"]), {"evidence": []})
            return io.BytesIO(json.dumps(envelope).encode())

        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-only", "OPENAI_BASE_URL": ""}), patch(
            "discovery.providers.urllib.request.urlopen", side_effect=fake_urlopen
        ):
            provider = Provider(models, self.root)
            self.assertEqual(provider.ask(ROLE, "supervise", {"evidence": []}), {"decision": "COMPLETE"})
            envelope["model"] = "unrequested-model"
            with self.assertRaisesRegex(ProviderError, "did not report model"):
                provider.ask(ROLE, "supervise", {"evidence": []})

    def test_openai_responses_supports_custom_base_url(self):
        models = {ROLE: {"provider": "openai", "model": "gpt-6.2-sol", "base_url": "https://proxy.example/v1/"}}
        envelope = {
            "status": "completed", "model": "gpt-6.2-sol",
            "output": [{"type": "message", "content": [{"type": "output_text", "text": '{"ok":true}'}]}],
        }
        seen = []

        def fake_urlopen(request, **_):
            seen.append(request.full_url)
            return io.BytesIO(json.dumps(envelope).encode())

        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-only"}), patch(
            "discovery.providers.urllib.request.urlopen", side_effect=fake_urlopen
        ):
            self.assertEqual(Provider(models, self.root).ask(ROLE, "supervise", {"evidence": []}), {"ok": True})
        self.assertEqual(seen, ["https://proxy.example/v1/responses"])

    def test_openai_responses_parses_sse_stream_completed_event(self):
        models = {ROLE: {"provider": "openai", "model": "gpt-6.2-sol", "effort": "xhigh"}}
        completed = {
            "type": "response.completed",
            "response": {
                "status": "completed", "model": "gpt-6.2-sol",
                "output": [{"type": "message", "content": [{"type": "output_text", "text": '{"decision":"CONTINUE"}'}]}],
            },
        }
        sse = (
            "event: response.created\n"
            'data: {"type":"response.created","response":{"model":"gpt-6.2-sol","status":"in_progress"}}\n\n'
            "event: response.output_text.delta\n"
            'data: {"type":"response.output_text.delta","delta":"{\\"decision\\":\\"CONTINUE\\"}"}\n\n'
            "event: response.completed\n"
            f"data: {json.dumps(completed)}\n\n"
            "data: [DONE]\n\n"
        )

        def fake_urlopen(request, **_):
            body = json.loads(request.data)
            self.assertTrue(body["stream"])
            self.assertEqual(body["reasoning"]["effort"], "xhigh")
            return io.BytesIO(sse.encode())

        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-only", "OPENAI_BASE_URL": ""}), patch(
            "discovery.providers.urllib.request.urlopen", side_effect=fake_urlopen
        ):
            self.assertEqual(Provider(models, self.root).ask(ROLE, "supervise", {"evidence": []}), {"decision": "CONTINUE"})

    def test_mock_supervisor_uses_evidence_to_plan_single_seed_confirmation(self):
        provider = Provider({ROLE: {"provider": "mock", "model": "mock"}}, self.root)
        no_effect = provider.ask(ROLE, "supervise", {"round": 1, "evidence": []})
        self.assertEqual(no_effect["decision"], "KILL")
        evidence = [{"id": "pilot-h01", "hypothesis_id": "h01", "status": "succeeded",
                     "metrics": {"effect": 0.25}}]
        promoted = provider.ask(ROLE, "supervise", {"round": 1, "evidence": evidence})
        self.assertEqual(promoted["decision"], "CONTINUE")
        self.assertEqual(promoted["recommended_experiments"][0]["num_seeds"], 1)
        final = provider.ask(ROLE, "supervise", {"round": 2, "evidence": evidence + [{
            "id": "confirm-h01", "hypothesis_id": "h01", "status": "succeeded", "rigor": "confirmation",
            "metrics": {"effect": 0.25},
        }]})
        self.assertEqual(final["decision"], "COMPLETE")
        self.assertEqual(final["claims"][0]["evidence_ids"], ["pilot-h01", "confirm-h01"])


if __name__ == "__main__":
    unittest.main()
