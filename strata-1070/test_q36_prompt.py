import unittest
from unittest.mock import patch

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
            ids, _, _ = server._messages_prompt({"messages": messages, "max_tokens": 8})
        self.assertEqual(ids, expected)


if __name__ == "__main__":
    unittest.main()
