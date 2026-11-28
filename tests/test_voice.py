import json
import tempfile
import unittest
from pathlib import Path

from skillforge.voice import ElevenLabsAPIError, ElevenLabsClient, narration_text


class FakeTransport:
    def __init__(self, result):
        self.result = result
        self.calls = []

    def __call__(self, method, url, headers, body, timeout):
        self.calls.append((method, url, dict(headers), body))
        return self.result


class ElevenLabsTests(unittest.TestCase):
    def test_text_to_speech_posts_expected_payload(self):
        transport = FakeTransport((200, {}, b"mp3-bytes"))
        client = ElevenLabsClient(api_key="xi-test", transport=transport)

        audio = client.text_to_speech("hello", voice_id="voice", model_id="model")

        self.assertEqual(audio, b"mp3-bytes")
        method, url, headers, body = transport.calls[0]
        self.assertEqual(method, "POST")
        self.assertIn("/v1/text-to-speech/voice", url)
        self.assertIn("output_format=mp3_44100_128", url)
        self.assertEqual(headers["xi-api-key"], "xi-test")
        self.assertEqual(json.loads(body.decode()), {"text": "hello", "model_id": "model"})

    def test_write_speech_creates_parent_and_file(self):
        transport = FakeTransport((200, {}, b"audio"))
        client = ElevenLabsClient(api_key="xi-test", transport=transport)
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary) / "nested" / "summary.mp3"
            written = client.write_speech("hello", target)
            self.assertEqual(written.read_bytes(), b"audio")

    def test_api_error_excludes_key(self):
        transport = FakeTransport((401, {}, b'{"detail":"bad key"}'))
        client = ElevenLabsClient(api_key="xi-secret", transport=transport)
        with self.assertRaises(ElevenLabsAPIError) as raised:
            client.text_to_speech("hello")
        self.assertIn("bad key", str(raised.exception))
        self.assertNotIn("xi-secret", str(raised.exception))

    def test_rejects_empty_text(self):
        client = ElevenLabsClient(api_key="xi-test", transport=FakeTransport((200, {}, b"x")))
        with self.assertRaisesRegex(ValueError, "non-empty"):
            client.text_to_speech("  ")

    def test_narration_text_is_concise(self):
        text = narration_text({"candidates": 2, "verified_skills": 1, "verified_success_rate": 1.0})
        self.assertIn("Induced 2 candidate skills", text)
        self.assertIn("Published 1 verified skills", text)
        self.assertIn("100 percent", text)


if __name__ == "__main__":
    unittest.main()
