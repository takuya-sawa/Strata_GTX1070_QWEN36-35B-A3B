import base64
import contextlib
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

import q36_openai_server as server


MODEL = "/home/owner/llama.cpp/models/Qwen3.6-35B-A3B-UD-IQ2_XXS.gguf"


class PromptReuseTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.chat = server.Chat(MODEL, 94208)

    def test_non_thinking_history_preserves_prefix(self):
        first = [{"role": "user", "content": "Remember the number 42."}]
        _, initial_ids = self.chat.prompt_ids(first, False)
        history = first + [
            {"role": "assistant", "content": "OK"},
            {"role": "user", "content": "What was the number?"},
        ]
        text, next_ids = self.chat.prompt_ids(history, False)
        self.assertEqual(next_ids[:len(initial_ids)], initial_ids)
        self.assertIn("<think>\n\n</think>\n\nOK", text)

    def test_thinking_mode_keeps_original_template_behavior(self):
        messages = [
            {"role": "user", "content": "First"},
            {"role": "assistant", "content": "<think>\nreason\n</think>\n\nanswer"},
            {"role": "user", "content": "Second"},
        ]
        text, _ = self.chat.prompt_ids(messages, True)
        original = self.chat.tpl.render(messages=messages, add_generation_prompt=True,
                                        enable_thinking=True)
        self.assertEqual(text, original)

    def test_anthropic_messages_use_same_prompt(self):
        messages = [
            {"role": "user", "content": "First"},
            {"role": "assistant", "content": "OK"},
            {"role": "user", "content": "Second"},
        ]
        _, expected = self.chat.prompt_ids(messages, False)
        with patch.object(server, "CHAT", self.chat), patch.object(
            server, "CFG", server.argparse.Namespace(ctx=94208)
        ):
            ids, _, _, _ = server._messages_prompt({"messages": messages, "max_tokens": 8})
        self.assertEqual(ids, expected)

    def test_images_are_ordered_and_forwarded_for_both_apis(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = [Path(directory) / "0123456789abcdef.sve", Path(directory) / "fedcba9876543210.sve"]
            for path, data in zip(paths, (b"first embedding", b"second embedding")):
                path.write_bytes(data)
            vision = Mock()
            vision.alive.return_value = True
            vision.batch.return_value = contextlib.nullcontext()
            vision.encode_all.return_value = [(paths[0], 2), (paths[1], 3)]
            data = [base64.b64encode(b"first").decode(), base64.b64encode(b"second").decode()]
            cases = [
                [{"type": "image", "source": {"type": "base64", "data": value}} for value in data],
                [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + value}} for value in data],
            ]
            for blocks in cases:
                with self.subTest(kind=blocks[0]["type"]), patch.object(server, "CHAT", self.chat), \
                        patch.object(server, "VISION", vision):
                    ids, pictures = server._prompt_with_pictures(
                        [{"role": "user", "content": [blocks[0], {"type": "text", "text": "compare"}, blocks[1]]}],
                        False,
                    )
                    pad = self.chat.tok.encode("<|image_pad|>", parse_special=True)[0]
                    self.assertEqual(ids.count(pad), 5)
                    self.assertEqual(pictures, ([b"first embedding", b"second embedding"],
                                                ["0123456789abcdef", "fedcba9876543210"]))
                    vision.encode_all.assert_called_with([b"first", b"second"])

    def test_invalid_images_are_rejected_instead_of_dropped(self):
        with patch.object(server, "CHAT", self.chat):
            for block in ({"type": "image", "source": {"type": "base64", "data": "!"}},
                          {"type": "image_url", "image_url": {"url": "file:///etc/passwd"}}):
                with self.subTest(block=block), self.assertRaises(ValueError):
                    server._prompt_with_pictures([{"role": "user", "content": [block]}], False)
            with self.assertRaisesRegex(ValueError, "literal vision markers"):
                server._prompt_with_pictures([{"role": "user", "content": [
                    {"type": "text", "text": "<|image_pad|>"},
                    {"type": "image", "source": {"type": "base64", "data": "eA=="}},
                ]}], False)

    def test_engine_receives_embeddings_and_image_cache_keys(self):
        engine = server.Engine.__new__(server.Engine)
        engine.lock = threading.Lock()
        engine.metrics_lock = threading.Lock()
        engine.p = Mock()
        engine.p.poll.return_value = None
        engine.request_count = 0
        engine._record_request = Mock()
        lines = iter(["T 12", "DONE 1 3 2 3 stop"])
        seen = []

        def line():
            if not seen:
                command = engine.p.stdin.write.call_args.args[0]
                fields = command.split()
                self.assertEqual(fields[:3], ["GENI", "4", "img_keys=0123456789abcdef,fedcba9876543210"])
                path = Path(fields[3])
                self.assertEqual(path.read_bytes(), b"firstsecond")
                seen.append(path)
            return next(lines)

        engine._line = line
        result = engine.generate([1, 2, 3], 4, {}, None,
                                 ([b"first", b"second"], ["0123456789abcdef", "fedcba9876543210"]))
        self.assertEqual(result[:2], ([12], "stop"))
        self.assertFalse(seen[0].exists())


if __name__ == "__main__":
    unittest.main()
